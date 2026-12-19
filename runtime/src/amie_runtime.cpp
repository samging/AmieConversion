// ExecuTorch runtime behind the C functions in amie_runtime.h.
//
// A model is an executorch::extension::Module over a memory-mapped .pte, with its .ptd weight files.
// Each run wraps the caller's buffers as tensors without copying, executes the method, and copies the
// outputs out: ExecuTorch returns outputs in the method's planned memory, which the next run overwrites.

#include "amie_runtime.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/platform/runtime.h>

#ifndef AMIE_EXECUTORCH_VERSION
#define AMIE_EXECUTORCH_VERSION "unknown"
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

// The failure of a call, carried to the C boundary and stored for amie_last_error.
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
        last_error = std::string("amie_runtime: ") + e.what();
    } catch (...) {
        last_error = "amie_runtime: unknown C++ exception";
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

}  // namespace

struct AmieModel {
    std::unique_ptr<Module> module;
    std::vector<std::string> method_names;
    bool has_data_files = false;
    std::mutex mutex;

    MethodMeta meta(const char* method) {
        if (!method) fail("null method name");
        return take(module->method_meta(method), std::string("method_meta(") + method + ")");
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
void require_embedded_delegate_weights(AmieModel& model, const std::string& pte_path) {
    if (model.module->program()->get_named_data_map().ok()) return;
    for (const auto& name : model.method_names) {
        if (model.meta(name.c_str()).uses_backend("XnnpackBackend")) {
            fail(pte_path + " keeps its XNNPACK weights in a separate .ptd file; pass that file when loading");
        }
    }
}

}  // namespace

struct AmieOutput {
    int32_t dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

struct AmieOutputs {
    std::vector<AmieOutput> values;
};

extern "C" {

AmieModel* amie_model_load(const char* pte_path, const char* const* ptd_paths, size_t n_ptd) {
    return guarded<AmieModel*>(nullptr, [&]() -> AmieModel* {
        if (!pte_path) fail("null .pte path");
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

        auto model = std::make_unique<AmieModel>();
        model->module = std::make_unique<Module>(pte_path, std::move(data_files), Module::LoadMode::Mmap);
        check(model->module->load(), std::string("loading ") + pte_path);
        for (const auto& name : take(model->module->method_names(), "method_names")) {
            model->method_names.push_back(name);
        }
        model->has_data_files = has_data_files;
        if (!has_data_files) require_embedded_delegate_weights(*model, pte_path);
        return model.release();
    });
}

void amie_model_free(AmieModel* model) {
    delete model;
}

int32_t amie_model_num_methods(AmieModel* model) {
    return guarded<int32_t>(-1, [&]() -> int32_t {
        if (!model) fail("null model");
        return static_cast<int32_t>(model->method_names.size());
    });
}

const char* amie_model_method_name(AmieModel* model, size_t index) {
    return guarded<const char*>(nullptr, [&]() -> const char* {
        if (!model) fail("null model");
        if (index >= model->method_names.size()) fail("method index " + std::to_string(index) + " out of range");
        return model->method_names[index].c_str();
    });
}

int32_t amie_method_num_inputs(AmieModel* model, const char* method) {
    return guarded<int32_t>(-1, [&]() -> int32_t {
        if (!model) fail("null model");
        std::lock_guard<std::mutex> lock(model->mutex);
        return static_cast<int32_t>(model->meta(method).num_inputs());
    });
}

int32_t amie_method_num_outputs(AmieModel* model, const char* method) {
    return guarded<int32_t>(-1, [&]() -> int32_t {
        if (!model) fail("null model");
        std::lock_guard<std::mutex> lock(model->mutex);
        return static_cast<int32_t>(model->meta(method).num_outputs());
    });
}

int32_t amie_method_input(AmieModel* model, const char* method, size_t index, int32_t* is_tensor, int32_t* dtype,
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

int32_t amie_method_output(AmieModel* model, const char* method, size_t index, int32_t* is_tensor, int32_t* dtype,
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

AmieOutputs* amie_model_run(AmieModel* model, const char* method, size_t n_inputs, const void* const* data,
                            const int32_t* dtypes, const int64_t* const* shapes, const size_t* ndims) {
    return guarded<AmieOutputs*>(nullptr, [&]() -> AmieOutputs* {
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
        auto executed = model->module->execute(method, inputs);
        if (!executed.ok() && !model->has_data_files) {
            check(executed.error(), std::string("running ") + method +
                                        " (no .ptd was loaded; if this program keeps its weights in one, pass it)");
        }
        auto values = take(std::move(executed), std::string("running ") + method);

        auto outputs = std::make_unique<AmieOutputs>();
        outputs->values.reserve(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            const EValue& value = values[i];
            AmieOutput out;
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

size_t amie_outputs_count(const AmieOutputs* outputs) {
    return outputs ? outputs->values.size() : 0;
}

int32_t amie_outputs_get(const AmieOutputs* outputs, size_t index, int32_t* dtype, const int64_t** shape,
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

void amie_outputs_free(AmieOutputs* outputs) {
    delete outputs;
}

size_t amie_last_error(char* buf, size_t cap) {
    if (buf && cap > 0) {
        size_t n = std::min(cap - 1, last_error.size());
        std::memcpy(buf, last_error.data(), n);
        buf[n] = '\0';
    }
    return last_error.size();
}

const char* amie_runtime_version(void) {
    return AMIE_EXECUTORCH_VERSION;
}

}  // extern "C"
