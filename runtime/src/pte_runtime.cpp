// ExecuTorch runtime behind the C functions in pte_runtime.h.
//
// A model is an executorch::extension::Module over a memory-mapped .pte, with its .ptd weight files.
// Each run wraps the caller's buffers as tensors without copying, executes the method, and copies the
// outputs out: ExecuTorch returns outputs in the method's planned memory, which the next run overwrites.
//
// Built twice: libpte_runtime, with ExecuTorch and its CPU kernels inside; and with PTE_WITH_MLX libpte_mlx_runtime (mlx/), for
// the GPU of a Mac with Apple silicon, linked to the libraries of ExecuTorch's and MLX's own packages.

#include "pte_runtime.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if PTE_WITH_XNNPACK
#include <executorch/backends/xnnpack/runtime/XNNPACKBackend.h>
#endif
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#if PTE_WITH_MLX
#include <executorch/extension/llm/cache/cache.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <mlx/backend/metal/metal.h>
#include <mlx/device.h>
#include <mlx/memory.h>
#else
#include <executorch/extension/threadpool/threadpool.h>
#endif
#include <executorch/runtime/backend/backend_options_map.h>
#include <executorch/runtime/backend/options.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/hierarchical_allocator.h>
#include <executorch/runtime/platform/runtime.h>

#ifndef _WIN32
#include <sys/mman.h>
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#ifndef PTE_EXECUTORCH_VERSION
#define PTE_EXECUTORCH_VERSION "unknown"
#endif

namespace {

using executorch::aten::ScalarType;
using executorch::aten::SizesType;
using executorch::extension::Module;
using executorch::extension::TensorPtr;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::MethodMeta;
using executorch::runtime::Result;
using executorch::runtime::Tag;

thread_local std::string last_error;

// The failure of a call, carried to the C boundary and stored for pte_last_error.
struct Failure {
    std::string message;
};

[[noreturn]] void fail(std::string message) {
    throw Failure{std::move(message)};
}

void check(Error error, const std::string& what) {
    if (error != Error::Ok) {
        fail(what + ": " + executorch::runtime::to_string(error) + " (error " +
             std::to_string(static_cast<int>(error)) + ")");
    }
}

template <typename T>
T take(Result<T>&& result, const std::string& what) {
    check(result.error(), what);
    return std::move(result.get());
}

// Runs `body` and turns any exception into `fallback` plus a stored message. Exceptions must not cross the C ABI.
template <typename T, typename F>
T guarded(T fallback, F&& body) {
    try {
        return body();
    } catch (const Failure& failure) {
        last_error = failure.message;
    } catch (const std::exception& e) {
        last_error = std::string("pte_runtime: ") + e.what();
    } catch (...) {
        last_error = "pte_runtime: unknown C++ exception";
    }
    return fallback;
}

size_t element_size(ScalarType type) {
    switch (type) {
        case ScalarType::Byte:
        case ScalarType::Char:
        case ScalarType::Bool:
            return 1;
        case ScalarType::Short:
        case ScalarType::Half:
        case ScalarType::BFloat16:
            return 2;
        case ScalarType::Int:
        case ScalarType::Float:
            return 4;
        case ScalarType::Long:
        case ScalarType::Double:
            return 8;
        default:
            fail("unsupported dtype code " + std::to_string(static_cast<int>(type)));
    }
}

struct Value {
    int32_t is_tensor = 0;
    int32_t dtype = 0;
    std::vector<int64_t> shape;
};

Value describe(Result<Tag> tag, std::function<Result<executorch::runtime::TensorInfo>()> tensor_meta,
               const std::string& what) {
    Value value;
    if (take(std::move(tag), what) != Tag::Tensor) {
        return value;
    }
    auto info = take(tensor_meta(), what);
    value.is_tensor = 1;
    value.dtype = static_cast<int32_t>(info.scalar_type());
    for (auto size : info.sizes()) {
        value.shape.push_back(size);
    }
    return value;
}

int32_t write_value(const Value& value, int32_t* is_tensor, int32_t* dtype, int64_t* shape, size_t shape_cap,
                    size_t* ndim) {
    if (is_tensor) *is_tensor = value.is_tensor;
    if (!value.is_tensor) {
        if (ndim) *ndim = 0;
        return 0;
    }
    if (dtype) *dtype = value.dtype;
    if (ndim) *ndim = value.shape.size();
    if (shape) {
        std::memcpy(shape, value.shape.data(), std::min(shape_cap, value.shape.size()) * sizeof(int64_t));
    }
    return 0;
}

// The memory a method plans for itself: its KV cache, and room for the most it can answer, which is 0.6 GB of logits for
// 1024 tokens of a language model that answers one. ExecuTorch's own is filled with zeros and so taken whole; this is the
// system's, zero as well and taken a page at a time when it is written.
class PlannedMemory {
public:
    explicit PlannedMemory(const MethodMeta& meta) {
        for (size_t i = 0; i < meta.num_memory_planned_buffers(); ++i) {
            auto size = static_cast<size_t>(take(meta.memory_planned_buffer_size(i), "the size of a planned buffer"));
            buffers_.push_back({nullptr, size});
            if (size == 0) continue;
#ifdef _WIN32
            buffers_.back().first = std::calloc(size, 1);
            if (!buffers_.back().first) fail("no memory for " + std::to_string(size) + " bytes");
#else
            void* at = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (at == MAP_FAILED) fail("no memory for " + std::to_string(size) + " bytes");
            buffers_.back().first = at;
#endif
        }
        for (auto& [at, size] : buffers_) spans_.emplace_back(static_cast<uint8_t*>(at), size);
        allocator_ = std::make_unique<executorch::runtime::HierarchicalAllocator>(
            executorch::runtime::Span<executorch::runtime::Span<uint8_t>>(spans_.data(), spans_.size()));
    }
    ~PlannedMemory() {
        for (auto& [at, size] : buffers_) {
#ifdef _WIN32
            std::free(at);
#else
            if (at) munmap(at, size);
#endif
        }
    }
    PlannedMemory(const PlannedMemory&) = delete;
    PlannedMemory& operator=(const PlannedMemory&) = delete;
    executorch::runtime::HierarchicalAllocator* get() { return allocator_.get(); }

private:
    std::vector<std::pair<void*, size_t>> buffers_;
    std::vector<executorch::runtime::Span<uint8_t>> spans_;
    std::unique_ptr<executorch::runtime::HierarchicalAllocator> allocator_;
};

#if PTE_WITH_MLX
// The GPU does the work: nothing of a program for MLX waits for a CPU thread
uint32_t default_threads() { return 1; }
class ThreadsInUse {
public:
    explicit ThreadsInUse(uint32_t) {}
};

namespace cache = executorch::extension::llm::cache;
constexpr char kMlx[] = "MLXBackend";

// What MLX keeps of freed buffers to use again. Its own limit is most of the Mac's memory, which a long prompt would fill
constexpr size_t kMlxKeeps = size_t{256} << 20;
#else
executorch::extension::threadpool::ThreadPool& thread_pool() {
    auto* pool = executorch::extension::threadpool::get_threadpool();
    if (!pool) fail("ExecuTorch has no thread pool here");
    return *pool;
}

// The threads of a model nobody chose a number for: ExecuTorch's own, one per fast core. It takes the cores of an Apple
// processor it doesn't know for fast ones, all ten of an M5 with four, and the slow ones make the others wait at every
// operator. There it is half as many again as the fast ones, which was as fast as any number for big models and small.
uint32_t default_threads() {
    static const uint32_t threads = [] {
        auto count = static_cast<uint32_t>(std::max<size_t>(thread_pool().get_thread_count(), 1));
#ifdef __APPLE__
        int32_t fast = 0;
        size_t size = sizeof(fast);
        char second[32] = {};
        size_t length = sizeof(second) - 1;
        if (sysctlbyname("hw.perflevel0.physicalcpu", &fast, &size, nullptr, 0) == 0 && fast > 0 &&
            sysctlbyname("hw.perflevel1.name", second, &length, nullptr, 0) == 0 && std::strcmp(second, "Efficiency") == 0) {
            count = std::min(count, static_cast<uint32_t>(fast + (fast + 1) / 2));
        }
#endif
        return count;
    }();
    return threads;
}

// ExecuTorch's pool with as many threads as a model runs on, while it loads or runs. The pool is the process's and may be
// replaced only while nothing runs on it: models of one number run side by side, one of another waits for them.
class ThreadsInUse {
public:
    explicit ThreadsInUse(uint32_t threads) : shared_(in_use()) {
        if (thread_pool().get_thread_count() == threads) return;
        shared_.unlock();
        alone_ = std::unique_lock<std::shared_mutex>(in_use());
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        if (!thread_pool()._unsafe_reset_threadpool(threads)) fail("no thread pool of " + std::to_string(threads));
#pragma GCC diagnostic pop
    }

private:
    static std::shared_mutex& in_use() {
        static std::shared_mutex mutex;
        return mutex;
    }
    std::shared_lock<std::shared_mutex> shared_;
    std::unique_lock<std::shared_mutex> alone_;
};
#endif

}  // namespace

struct PteModel {
    // What the backends are told as their parts load, which is at a method's first use: kept as long as the module
    executorch::runtime::BackendOptions<2> options;
    executorch::runtime::LoadBackendOptionsMap backend_options;
    std::unordered_map<std::string, std::unique_ptr<PlannedMemory>> planned;
    std::unique_ptr<Module> module;
    std::vector<std::string> method_names;
    bool has_data_files = false;
    std::string packed_path;  // empty: its packed weights are in memory
    uint32_t threads = 1;
    std::mutex mutex;
#if PTE_WITH_MLX
    // The keys and values of what it read, beside the program; the registry is where MLX finds them as `forward` loads
    std::shared_ptr<cache::Cache> kept;
    std::unique_ptr<cache::InstallGuard> installed;
    cache::SequenceControl* sequence = nullptr;
    int64_t read = 0;
    int64_t at_once = 0;
#endif

    MethodMeta meta(const char* method) {
        if (!method) fail("null method name");
        return take(module->method_meta(method), std::string("method_meta(") + method + ")");
    }

    // Loads [method] in memory of its own, unless it is loaded
    void load(const std::string& method) {
        if (module->is_method_loaded(method)) return;
        auto memory = std::make_unique<PlannedMemory>(meta(method.c_str()));
        check(module->load_method(method, memory->get()), "loading " + method);
        planned[method] = std::move(memory);
    }

#if PTE_WITH_MLX
    std::vector<int64_t> numbers(const std::string& method) {
        auto values = take(module->execute(method), method);
        if (values.size() != 1) fail(method + " answers " + std::to_string(values.size()) + " values");
        if (values[0].isInt()) return {values[0].toInt()};
        const auto& tensor = values[0].toTensor();
        if (tensor.scalar_type() != ScalarType::Int) fail(method + " is not of int32");
        const auto* at = tensor.const_data_ptr<int32_t>();
        return std::vector<int64_t>(at, at + tensor.numel());
    }

    bool has(const char* method) const {
        return std::find(method_names.begin(), method_names.end(), method) != method_names.end();
    }

    // The cache the program's layers ask for, in their sizes, with room for `capacity` tokens
    void keep(int32_t capacity) {
        if (!has("get_n_caches")) return;
        const auto heads = numbers("get_kv_heads"), sizes = numbers("get_head_dims"), windows = numbers("get_windows");
        if (heads.empty() || heads.size() != sizes.size() || heads.size() != windows.size()) fail("the program's cache sizes don't go together");
        cache::CacheGeometry geometry;
        for (size_t i = 0; i < heads.size(); ++i) {
            cache::LayerGeometry layer;
            layer.policy = windows[i] > 0 ? cache::LayerPolicy{cache::LayerPolicy::Kind::Ring, static_cast<int>(windows[i])} : cache::LayerPolicy{};
            layer.n_kv_heads = static_cast<int>(heads[i]);
            layer.head_dim = static_cast<int>(sizes[i]);
            geometry.layers.push_back(layer);
        }
        cache::CacheConfig config{};
        config.capacity = capacity > 0 ? capacity : static_cast<int>(numbers("get_max_context_len").at(0));
        config.kv_dtype = static_cast<int>(numbers("get_kv_dtype").at(0));
        at_once = numbers("get_max_seq_len").at(0);
        config.max_write = static_cast<int>(at_once);
        if (!cache::valid(geometry, config)) fail("the program's cache sizes can't be kept");
        kept = take(cache::CacheFactory::global().build(kMlx, cache::kind::kSingle, geometry, config), "MLX's cache");
        sequence = kept->as<cache::SequenceControl>();
        if (!sequence) fail("MLX's cache can't go back to a new text");
        installed = std::make_unique<cache::InstallGuard>(kept);
        check(installed->set_option(options), "naming MLX's cache");
        check(backend_options.set_options(kMlx, options.view()), "MLX's options");
    }

    // Before a run of `count` tokens from `position` on: what was read past it is forgotten
    void go_to(int64_t position, int64_t count) {
        if (position < 0 || position > read) fail("the run starts at position " + std::to_string(position) + ", and it has read up to " + std::to_string(read));
        if (count > at_once) fail("it reads " + std::to_string(at_once) + " tokens at once, not " + std::to_string(count));
        if (position + count > sequence->capacity()) fail("it keeps " + std::to_string(sequence->capacity()) + " tokens, not " + std::to_string(position + count));
        if (position == read) return;
        if (position == 0) sequence->clear();
        else if (!sequence->rewind(static_cast<int>(position))) fail("it can't go back to position " + std::to_string(position) + ": what its sliding window let go of is needed there");
        read = position;
    }
#endif
};

namespace {

std::string sibling_ptd(const std::string& pte_path) {
    auto slash = pte_path.find_last_of('/');
    auto dot = pte_path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return pte_path + ".ptd";
    return pte_path.substr(0, dot) + ".ptd";
}

bool file_exists(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

// A program whose XNNPACK weights were moved to a .ptd has no weights of its own, and ExecuTorch's XNNPACK
// delegate dereferences the missing data map instead of failing. Refuse such a program up front.
void require_embedded_delegate_weights(PteModel& model, const std::string& pte_path) {
    if (model.module->program()->get_named_data_map().ok()) return;
    for (const auto& name : model.method_names) {
        if (model.meta(name.c_str()).uses_backend("XnnpackBackend")) {
            fail(pte_path + " keeps its XNNPACK weights in a separate .ptd file; pass that file when loading");
        }
    }
}

}  // namespace

struct PteOutput {
    int32_t dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

struct PteOutputs {
    std::vector<PteOutput> values;
};

extern "C" {

PteModel* pte_model_load(const char* pte_path, const char* const* ptd_paths, size_t n_ptd) {
    return pte_model_load_with(pte_path, ptd_paths, n_ptd, nullptr, 0);
}

PteModel* pte_model_load_with(const char* pte_path, const char* const* ptd_paths, size_t n_ptd, const char* packed_path, int32_t threads) {
    return guarded<PteModel*>(nullptr, [&]() -> PteModel* {
        if (!pte_path) fail("null .pte path");
        if (threads < 0) fail("a model runs on 1 thread or more, not " + std::to_string(threads));
        executorch::runtime::runtime_init();

        std::vector<std::string> data_files;
        for (size_t i = 0; i < n_ptd; ++i) {
            if (!ptd_paths || !ptd_paths[i]) fail("null .ptd path at " + std::to_string(i));
            data_files.emplace_back(ptd_paths[i]);
        }
        if (data_files.empty()) {
            // pt2Topte writes the weights next to the program as <stem>.ptd.
            std::string sibling = sibling_ptd(pte_path);
            if (file_exists(sibling)) data_files.push_back(sibling);
        }
        const bool has_data_files = !data_files.empty();

        auto model = std::make_unique<PteModel>();
        const uint32_t by_default = default_threads();
        const uint32_t cores = std::max(std::thread::hardware_concurrency(), by_default);
        model->threads = threads == 0 ? by_default : std::min(static_cast<uint32_t>(threads), cores);
        model->module = std::make_unique<Module>(pte_path, std::move(data_files), Module::LoadMode::Mmap);
        if (packed_path) {
            // ExecuTorch cuts a longer value without a word, and the file would be another
            if (std::strlen(packed_path) >= executorch::runtime::kMaxOptionValueLength)
                fail(std::string("the path of the packed weights is over ") + std::to_string(executorch::runtime::kMaxOptionValueLength - 1) + " characters: " + packed_path);
            model->packed_path = packed_path;
            check(model->options.set_option("weight_cache_enabled", true), "asking for XNNPACK's weight cache");
            check(model->options.set_option("packed_cache_path", packed_path), std::string("the path ") + packed_path);
            check(model->backend_options.set_options("XnnpackBackend", model->options.view()), "XNNPACK's options");
            check(model->module->load(model->backend_options), std::string("loading ") + pte_path);
        } else {
            check(model->module->load(), std::string("loading ") + pte_path);
        }
        for (const auto& name : take(model->module->method_names(), "method_names")) {
            model->method_names.push_back(name);
        }
        model->has_data_files = has_data_files;
        if (!has_data_files) require_embedded_delegate_weights(*model, pte_path);
        // The weights are packed as a method loads: now, so that the caller can ask where they went (pte_model_packed)
        if (packed_path) {
            ThreadsInUse pool(model->threads);
            for (const auto& name : model->method_names) model->load(name);
        }
        return model.release();
    });
}

PteModel* pte_model_load_mlx(const char* pte_path, const char* const* ptd_paths, size_t n_ptd, int32_t capacity) {
    return guarded<PteModel*>(nullptr, [&]() -> PteModel* {
#if PTE_WITH_MLX
        if (!pte_path) fail("null .pte path");
        if (capacity < 0) fail("a model keeps 1 token or more, not " + std::to_string(capacity));
        if (!::mlx::core::metal::is_available()) fail("no GPU for MLX here: it runs on a Mac with Apple silicon");
        executorch::runtime::runtime_init();
        static const size_t limited = ::mlx::core::set_cache_limit(kMlxKeeps);
        (void)limited;
        std::vector<std::string> data_files;
        for (size_t i = 0; i < n_ptd; ++i) {
            if (!ptd_paths || !ptd_paths[i]) fail("null .ptd path at " + std::to_string(i));
            data_files.emplace_back(ptd_paths[i]);
        }
        auto model = std::make_unique<PteModel>();
        model->has_data_files = !data_files.empty();
        model->module = std::make_unique<Module>(pte_path, std::move(data_files), Module::LoadMode::Mmap);
        check(model->module->load(), std::string("loading ") + pte_path);
        for (const auto& name : take(model->module->method_names(), "method_names")) model->method_names.push_back(name);
        if (!model->has("forward") || !model->meta("forward").uses_backend(kMlx)) fail(std::string(pte_path) + " was not made for MLX");
        model->keep(capacity);
        auto memory = std::make_unique<PlannedMemory>(model->meta("forward"));
        check(model->module->load_method("forward", memory->get(), nullptr, model->sequence ? &model->backend_options : nullptr), "loading forward on MLX");
        model->planned["forward"] = std::move(memory);
        return model.release();
#else
        (void)pte_path; (void)ptd_paths; (void)n_ptd; (void)capacity;
        fail("this library has no MLX: libpte_mlx_runtime does, on a Mac with Apple silicon");
#endif
    });
}

int32_t pte_model_capacity(PteModel* model) {
    return guarded<int32_t>(-1, [&]() -> int32_t {
        if (!model) fail("null model");
#if PTE_WITH_MLX
        if (model->sequence) return model->sequence->capacity();
#endif
        return 0;
    });
}

size_t pte_mlx_device(char* buf, size_t cap) {
    return guarded<size_t>(0, [&]() -> size_t {
        std::string said;
#if PTE_WITH_MLX
        if (!::mlx::core::metal::is_available()) return 0;
        auto text = [](const char* name) {
            const auto& info = ::mlx::core::device_info(::mlx::core::Device(::mlx::core::Device::gpu));
            auto at = info.find(name);
            const auto* value = at == info.end() ? nullptr : std::get_if<std::string>(&at->second);
            return value ? *value : std::string("unknown");
        };
        // "applegpu_g17g": the generation, 13 for an M1, 15 for an M3, 17 for an M5
        const std::string architecture = text("architecture");
        int generation = 0;
        for (char c : architecture.substr(std::min(architecture.size(), architecture.find("_g") + 2)))
            if (c >= '0' && c <= '9') generation = generation * 10 + (c - '0'); else break;
        said = "chip=" + text("device_name") + "\narchitecture=" + architecture +
               "\nneural_accelerators=" + (::mlx::core::metal::is_nax_available() ? "1" : "0") +
               "\nbfloat16=" + (generation >= 15 ? "1" : "0") +
               "\nactive_memory=" + std::to_string(::mlx::core::get_active_memory()) +
               "\ncache_memory=" + std::to_string(::mlx::core::get_cache_memory());
#endif
        if (buf && cap > 0) {
            size_t n = std::min(cap - 1, said.size());
            std::memcpy(buf, said.data(), n);
            buf[n] = '\0';
        }
        return said.size();
    });
}

int32_t pte_model_threads(PteModel* model) {
    return guarded<int32_t>(-1, [&]() -> int32_t {
        if (!model) fail("null model");
        return static_cast<int32_t>(model->threads);
    });
}

int32_t pte_model_packed(PteModel* model, int64_t* mapped, int64_t* in_memory, int64_t* again) {
    return guarded<int32_t>(-1, [&]() -> int32_t {
        if (!model) fail("null model");
        if (mapped) *mapped = 0;
        if (in_memory) *in_memory = 0;
        if (again) *again = 0;
        if (model->packed_path.empty()) return 0;
#if PTE_WITH_XNNPACK
        using Reason = executorch::backends::xnnpack::PackedCacheHeapReason;
        for (const auto& cache : executorch::backends::xnnpack::get_packed_cache_report().per_cache) {
            if (cache.path != model->packed_path) continue;
            auto of = [&](Reason reason) { return cache.stats.heap_bytes_by_reason[static_cast<size_t>(reason)]; };
            if (mapped) *mapped = cache.stats.mapped_bytes;
            if (in_memory) *in_memory = of(Reason::NoFileBacking) + of(Reason::GrowFailed) + of(Reason::MmapFailed);
            if (again) *again = of(Reason::RepackAfterLoad);
            return cache.stats.last_errno;
        }
#endif
        return 0;
    });
}

void pte_model_free(PteModel* model) {
    delete model;
}

int32_t pte_model_num_methods(PteModel* model) {
    return guarded<int32_t>(-1, [&]() -> int32_t {
        if (!model) fail("null model");
        return static_cast<int32_t>(model->method_names.size());
    });
}

const char* pte_model_method_name(PteModel* model, size_t index) {
    return guarded<const char*>(nullptr, [&]() -> const char* {
        if (!model) fail("null model");
        if (index >= model->method_names.size()) fail("method index " + std::to_string(index) + " out of range");
        return model->method_names[index].c_str();
    });
}

int32_t pte_method_num_inputs(PteModel* model, const char* method) {
    return guarded<int32_t>(-1, [&]() -> int32_t {
        if (!model) fail("null model");
        std::lock_guard<std::mutex> lock(model->mutex);
        return static_cast<int32_t>(model->meta(method).num_inputs());
    });
}

int32_t pte_method_num_outputs(PteModel* model, const char* method) {
    return guarded<int32_t>(-1, [&]() -> int32_t {
        if (!model) fail("null model");
        std::lock_guard<std::mutex> lock(model->mutex);
        return static_cast<int32_t>(model->meta(method).num_outputs());
    });
}

int32_t pte_method_input(PteModel* model, const char* method, size_t index, int32_t* is_tensor, int32_t* dtype,
                          int64_t* shape, size_t shape_cap, size_t* ndim) {
    return guarded<int32_t>(-1, [&]() -> int32_t {
        if (!model) fail("null model");
        std::lock_guard<std::mutex> lock(model->mutex);
        auto meta = model->meta(method);
        if (index >= meta.num_inputs()) fail("input index " + std::to_string(index) + " out of range");
        auto value = describe(meta.input_tag(index), [&] { return meta.input_tensor_meta(index); },
                              "input " + std::to_string(index));
        return write_value(value, is_tensor, dtype, shape, shape_cap, ndim);
    });
}

int32_t pte_method_output(PteModel* model, const char* method, size_t index, int32_t* is_tensor, int32_t* dtype,
                           int64_t* shape, size_t shape_cap, size_t* ndim) {
    return guarded<int32_t>(-1, [&]() -> int32_t {
        if (!model) fail("null model");
        std::lock_guard<std::mutex> lock(model->mutex);
        auto meta = model->meta(method);
        if (index >= meta.num_outputs()) fail("output index " + std::to_string(index) + " out of range");
        auto value = describe(meta.output_tag(index), [&] { return meta.output_tensor_meta(index); },
                              "output " + std::to_string(index));
        return write_value(value, is_tensor, dtype, shape, shape_cap, ndim);
    });
}

PteOutputs* pte_model_run(PteModel* model, const char* method, size_t n_inputs, const void* const* data,
                            const int32_t* dtypes, const int64_t* const* shapes, const size_t* ndims) {
    return guarded<PteOutputs*>(nullptr, [&]() -> PteOutputs* {
        if (!model) fail("null model");
        if (!method) fail("null method name");
        if (n_inputs > 0 && (!data || !dtypes || !shapes || !ndims)) fail("null input arrays");

        // The tensors borrow the caller's memory; they only live for this call.
        std::vector<TensorPtr> tensors;
        std::vector<EValue> inputs;
        tensors.reserve(n_inputs);
        inputs.reserve(n_inputs);
        for (size_t i = 0; i < n_inputs; ++i) {
            auto type = static_cast<ScalarType>(dtypes[i]);
            element_size(type);  // rejects unknown dtypes
            if (ndims[i] > 0 && !shapes[i]) fail("null shape for input " + std::to_string(i));
            std::vector<SizesType> sizes;
            for (size_t d = 0; d < ndims[i]; ++d) {
                if (shapes[i][d] < 0) fail("negative size in input " + std::to_string(i));
                sizes.push_back(static_cast<SizesType>(shapes[i][d]));
            }
            if (!data[i]) fail("null data for input " + std::to_string(i));
            tensors.push_back(executorch::extension::from_blob(const_cast<void*>(data[i]), std::move(sizes), type));
            inputs.emplace_back(tensors.back());
        }

        std::lock_guard<std::mutex> lock(model->mutex);
        ThreadsInUse pool(model->threads);
        try {
            model->load(method);
        } catch (const Failure& failure) {
            fail(std::string("running ") + method + ": " + failure.message +
                 (model->has_data_files ? "" : " (no .ptd was loaded; if this program keeps its weights in one, pass it)"));
        }
#if PTE_WITH_MLX
        const bool reads = model->sequence && std::strcmp(method, "forward") == 0;
        int64_t count = 0;
        if (reads) {
            // input_ids [1, n], cache_position [n]
            if (n_inputs != 2 || dtypes[1] != static_cast<int32_t>(ScalarType::Long) || ndims[1] != 1 || shapes[1][0] < 1) fail("forward takes tokens and their positions, int64 [1, n] and [n]");
            count = shapes[1][0];
            model->go_to(static_cast<const int64_t*>(data[1])[0], count);
        }
#endif
        auto executed = model->module->execute(method, inputs);
#if PTE_WITH_MLX
        if (reads && executed.ok()) {
            model->read += count;
        } else if (reads) {
            // Some layers may have kept the tokens and others not
            model->sequence->clear();
            model->read = 0;
        }
#endif
        if (!executed.ok() && !model->has_data_files) {
            check(executed.error(), std::string("running ") + method +
                                        " (no .ptd was loaded; if this program keeps its weights in one, pass it)");
        }
        auto values = take(std::move(executed), std::string("running ") + method);

        auto outputs = std::make_unique<PteOutputs>();
        outputs->values.reserve(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            const EValue& value = values[i];
            PteOutput out;
            if (value.isTensor()) {
                const auto& tensor = value.toTensor();
                out.dtype = static_cast<int32_t>(tensor.scalar_type());
                for (auto size : tensor.sizes()) out.shape.push_back(size);
                auto bytes = static_cast<const uint8_t*>(tensor.const_data_ptr());
                out.data.assign(bytes, bytes + tensor.nbytes());
            } else if (value.isInt()) {
                int64_t v = value.toInt();
                out.dtype = static_cast<int32_t>(ScalarType::Long);
                out.data.resize(sizeof v);
                std::memcpy(out.data.data(), &v, sizeof v);
            } else if (value.isDouble()) {
                double v = value.toDouble();
                out.dtype = static_cast<int32_t>(ScalarType::Double);
                out.data.resize(sizeof v);
                std::memcpy(out.data.data(), &v, sizeof v);
            } else if (value.isBool()) {
                out.dtype = static_cast<int32_t>(ScalarType::Bool);
                out.data.assign(1, value.toBool() ? 1 : 0);
            } else {
                fail("output " + std::to_string(i) + " is not a tensor or scalar (tag " +
                     std::to_string(static_cast<int>(value.tag)) + ")");
            }
            outputs->values.push_back(std::move(out));
        }
        return outputs.release();
    });
}

size_t pte_outputs_count(const PteOutputs* outputs) {
    return outputs ? outputs->values.size() : 0;
}

int32_t pte_outputs_get(const PteOutputs* outputs, size_t index, int32_t* dtype, const int64_t** shape,
                         size_t* ndim, const void** data, size_t* nbytes) {
    return guarded<int32_t>(-1, [&]() -> int32_t {
        if (!outputs) fail("null outputs");
        if (index >= outputs->values.size()) fail("output index " + std::to_string(index) + " out of range");
        const auto& out = outputs->values[index];
        if (dtype) *dtype = out.dtype;
        if (shape) *shape = out.shape.data();
        if (ndim) *ndim = out.shape.size();
        if (data) *data = out.data.data();
        if (nbytes) *nbytes = out.data.size();
        return 0;
    });
}

void pte_outputs_free(PteOutputs* outputs) {
    delete outputs;
}

size_t pte_last_error(char* buf, size_t cap) {
    if (buf && cap > 0) {
        size_t n = std::min(cap - 1, last_error.size());
        std::memcpy(buf, last_error.data(), n);
        buf[n] = '\0';
    }
    return last_error.size();
}

const char* pte_runtime_version(void) {
    return PTE_EXECUTORCH_VERSION;
}

}  // extern "C"
