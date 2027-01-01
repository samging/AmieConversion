// ExecuTorch runtime behind the C functions in pte_runtime.h.
//
// A model is an executorch::extension::Module over a memory-mapped .pte, with its .ptd weight files.
// Each run wraps the caller's buffers as tensors without copying, executes the method, and copies the
// outputs out: ExecuTorch returns outputs in the method's planned memory, which the next run overwrites.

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
#include <executorch/extension/threadpool/threadpool.h>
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

}  // namespace

struct PteModel {
    // What the backends are told as their parts load, which is at a method's first use: kept as long as the module
    executorch::runtime::BackendOptions<2> xnnpack_options;
    executorch::runtime::LoadBackendOptionsMap backend_options;
    std::unordered_map<std::string, std::unique_ptr<PlannedMemory>> planned;
    std::unique_ptr<Module> module;
    std::vector<std::string> method_names;
    bool has_data_files = false;
    std::string packed_path;  // empty: its packed weights are in memory
    uint32_t threads = 1;
    std::mutex mutex;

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
            check(model->xnnpack_options.set_option("weight_cache_enabled", true), "asking for XNNPACK's weight cache");
            check(model->xnnpack_options.set_option("packed_cache_path", packed_path), std::string("the path ") + packed_path);
            check(model->backend_options.set_options("XnnpackBackend", model->xnnpack_options.view()), "XNNPACK's options");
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
        auto executed = model->module->execute(method, inputs);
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
