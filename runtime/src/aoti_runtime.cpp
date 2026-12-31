// AOTInductor packages on libtorch, behind the C API of aoti_runtime.h.
#include "aoti_runtime.h"

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/version.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

thread_local std::string g_error;

// LibTorch 2.11 doesn't construct loaders safely side by side: the first ones of a process, made by several threads at once,
// fail ("No device information found") or crash
std::mutex g_loading;

void set_error(const std::string& message) { g_error = message; }

bool scalar_type_of(int32_t code, at::ScalarType* type) {
    switch (code) {
        case 0: *type = at::kByte; return true;
        case 1: *type = at::kChar; return true;
        case 2: *type = at::kShort; return true;
        case 3: *type = at::kInt; return true;
        case 4: *type = at::kLong; return true;
        case 5: *type = at::kHalf; return true;
        case 6: *type = at::kFloat; return true;
        case 7: *type = at::kDouble; return true;
        case 11: *type = at::kBool; return true;
        case 15: *type = at::kBFloat16; return true;
        default: return false;
    }
}

// The first line of a libtorch error: the rest is a C++ stack the JVM's caller can't use
std::string first_line(const char* what) {
    std::string message(what ? what : "unknown error");
    auto end = message.find('\n');
    return end == std::string::npos ? message : message.substr(0, end);
}

}  // namespace

struct AotiModel {
    std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader;
};

struct AotiOutputs {
    struct Output {
        int32_t dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Output> outputs;
};

extern "C" {

AotiModel* aotirt_model_load(const char* package_path, const char* model_name, size_t num_runners) {
    if (!package_path) { set_error("no package path"); return nullptr; }
    try {
        auto model = std::make_unique<AotiModel>();
        const std::lock_guard<std::mutex> one_at_a_time(g_loading);
        model->loader = std::make_unique<torch::inductor::AOTIModelPackageLoader>(
            package_path, model_name ? model_name : "model", /*run_single_threaded=*/false, std::max<size_t>(num_runners, 1));
        return model.release();
    } catch (const c10::Error& e) {
        set_error(std::string("libtorch could not load ") + package_path + ": " + first_line(e.what_without_backtrace()));
    } catch (const std::exception& e) {
        set_error(std::string("libtorch could not load ") + package_path + ": " + first_line(e.what()));
    }
    return nullptr;
}

void aotirt_model_free(AotiModel* model) { delete model; }

AotiOutputs* aotirt_model_run(AotiModel* model, size_t n_inputs, const void* const* data, const int32_t* dtypes,
                              const int64_t* const* shapes, const size_t* ndims) {
    if (!model || !model->loader) { set_error("no model"); return nullptr; }
    try {
        std::vector<at::Tensor> inputs;
        inputs.reserve(n_inputs);
        for (size_t i = 0; i < n_inputs; i++) {
            at::ScalarType type;
            if (!scalar_type_of(dtypes[i], &type)) {
                set_error("input " + std::to_string(i) + ": unknown dtype code " + std::to_string(dtypes[i]));
                return nullptr;
            }
            std::vector<int64_t> sizes(shapes[i], shapes[i] + ndims[i]);
            // Read in place: the call is synchronous and the package does not keep its inputs
            inputs.push_back(at::from_blob(const_cast<void*>(data[i]), sizes, at::TensorOptions().dtype(type)));
        }
        std::vector<at::Tensor> results = model->loader->run(inputs);
        auto outputs = std::make_unique<AotiOutputs>();
        for (const at::Tensor& result : results) {
            at::Tensor t = result.to(at::kCPU).contiguous();
            AotiOutputs::Output out;
            out.dtype = static_cast<int32_t>(t.scalar_type());
            out.shape.assign(t.sizes().begin(), t.sizes().end());
            out.bytes.resize(t.nbytes());
            if (t.nbytes() > 0) std::memcpy(out.bytes.data(), t.data_ptr(), t.nbytes());
            outputs->outputs.push_back(std::move(out));
        }
        return outputs.release();
    } catch (const c10::Error& e) {
        set_error("the package failed: " + first_line(e.what_without_backtrace()));
    } catch (const std::exception& e) {
        set_error("the package failed: " + first_line(e.what()));
    }
    return nullptr;
}

size_t aotirt_outputs_count(const AotiOutputs* outputs) { return outputs ? outputs->outputs.size() : 0; }

int32_t aotirt_outputs_get(const AotiOutputs* outputs, size_t index, int32_t* dtype, const int64_t** shape, size_t* ndim,
                           const void** data, size_t* nbytes) {
    if (!outputs || index >= outputs->outputs.size()) { set_error("output index out of range"); return -1; }
    const auto& out = outputs->outputs[index];
    if (dtype) *dtype = out.dtype;
    if (shape) *shape = out.shape.data();
    if (ndim) *ndim = out.shape.size();
    if (data) *data = out.bytes.data();
    if (nbytes) *nbytes = out.bytes.size();
    return 0;
}

void aotirt_outputs_free(AotiOutputs* outputs) { delete outputs; }

size_t aotirt_last_error(char* buf, size_t cap) {
    if (buf && cap > 0) {
        size_t n = std::min(cap - 1, g_error.size());
        std::memcpy(buf, g_error.data(), n);
        buf[n] = '\0';
    }
    return g_error.size();
}

const char* aotirt_runtime_version(void) { return TORCH_VERSION; }

}  // extern "C"
