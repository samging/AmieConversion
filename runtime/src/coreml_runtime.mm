// CoreML behind the C API of coreml_runtime.h. Compiled with ARC.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "coreml_runtime.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

thread_local std::string g_error;

void set_error(const std::string& message) { g_error = message; }

std::string describe(NSError* error) {
    return error ? std::string([[error localizedDescription] UTF8String]) : std::string("unknown error");
}

constexpr int32_t kInt32 = 3, kFloat16 = 5, kFloat32 = 6, kFloat64 = 7;

int32_t code_of(MLMultiArrayDataType type) {
    switch (type) {
        case MLMultiArrayDataTypeInt32: return kInt32;
        case MLMultiArrayDataTypeFloat16: return kFloat16;
        case MLMultiArrayDataTypeFloat32: return kFloat32;
        case MLMultiArrayDataTypeDouble: return kFloat64;
        default: return -1;
    }
}

bool type_of(int32_t code, MLMultiArrayDataType* type, size_t* size) {
    switch (code) {
        case kInt32: *type = MLMultiArrayDataTypeInt32; *size = 4; return true;
        case kFloat16: *type = MLMultiArrayDataTypeFloat16; *size = 2; return true;
        case kFloat32: *type = MLMultiArrayDataTypeFloat32; *size = 4; return true;
        case kFloat64: *type = MLMultiArrayDataTypeDouble; *size = 8; return true;
        default: return false;
    }
}

float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exponent = (h >> 10) & 0x1f;
    uint32_t mantissa = h & 0x3ff;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {  // subnormal: normalise it
            exponent = 127 - 15 + 1;
            while ((mantissa & 0x400) == 0) { mantissa <<= 1; exponent--; }
            bits = sign | (exponent << 23) | ((mantissa & 0x3ff) << 13);
        }
    } else if (exponent == 0x1f) {
        bits = sign | 0x7f800000 | (mantissa << 13);
    } else {
        bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

struct Feature {
    std::string name;
    int32_t dtype = -1;
    std::vector<int64_t> shape;
};

std::string type_name(MLFeatureType type) {
    switch (type) {
        case MLFeatureTypeInt64: return "an int64";
        case MLFeatureTypeDouble: return "a double";
        case MLFeatureTypeString: return "a string";
        case MLFeatureTypeImage: return "an image";
        case MLFeatureTypeDictionary: return "a dictionary";
        case MLFeatureTypeSequence: return "a sequence";
        default: return "not a multi-array";
    }
}

// The features of a description, sorted by name; false (and the error set) when one is not a multi-array.
bool features_of(NSDictionary<NSString*, MLFeatureDescription*>* byName, const char* what, std::vector<Feature>* out) {
    NSArray<NSString*>* names = [[byName allKeys] sortedArrayUsingSelector:@selector(compare:)];
    for (NSString* name in names) {
        MLFeatureDescription* description = byName[name];
        Feature feature;
        feature.name = [name UTF8String];
        if (description.type != MLFeatureTypeMultiArray) {
            set_error(std::string(what) + " '" + feature.name + "' is " + type_name(description.type) +
                      "; only multi-array features are taken");
            return false;
        }
        MLMultiArrayConstraint* constraint = description.multiArrayConstraint;
        feature.dtype = code_of(constraint.dataType);
        for (NSNumber* size in constraint.shape) feature.shape.push_back([size longLongValue]);
        out->push_back(std::move(feature));
    }
    return true;
}

int32_t describe_feature(const std::vector<Feature>& features, size_t index, const char** name, int32_t* dtype,
                         int64_t* shape, size_t shape_cap, size_t* ndim) {
    if (index >= features.size()) {
        set_error("feature index " + std::to_string(index) + " is out of range (" + std::to_string(features.size()) + ")");
        return -1;
    }
    const Feature& f = features[index];
    if (name) *name = f.name.c_str();
    if (dtype) *dtype = f.dtype;
    if (ndim) *ndim = f.shape.size();
    if (shape) std::copy_n(f.shape.begin(), std::min(shape_cap, f.shape.size()), shape);
    return 0;
}

}  // namespace

struct CoremlModel {
    MLModel* model = nil;
    NSURL* compiled = nil;  // the temporary .mlmodelc this load compiled, deleted on free
    std::vector<Feature> inputs;
    std::vector<Feature> outputs;
    std::mutex lock;
};

struct CoremlOutputs {
    struct Output {
        std::string name;
        int32_t dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Output> outputs;
};

extern "C" {

CoremlModel* coreml_model_load(const char* path, int32_t compute_units) {
    if (!path) { set_error("no model path"); return nullptr; }
    @autoreleasepool {
        NSString* file = [NSString stringWithUTF8String:path];
        NSURL* url = [NSURL fileURLWithPath:file];
        if (![[NSFileManager defaultManager] fileExistsAtPath:file]) {
            set_error(std::string("no CoreML model at ") + path);
            return nullptr;
        }
        NSURL* compiled = url;
        NSURL* temporary = nil;
        if (![[[file pathExtension] lowercaseString] isEqualToString:@"mlmodelc"]) {
            NSError* error = nil;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            compiled = [MLModel compileModelAtURL:url error:&error];
#pragma clang diagnostic pop
            if (!compiled) {
                set_error(std::string("CoreML could not compile ") + path + ": " + describe(error));
                return nullptr;
            }
            temporary = compiled;
        }
        MLModelConfiguration* configuration = [[MLModelConfiguration alloc] init];
        switch (compute_units) {
            case COREML_COMPUTE_CPU_ONLY: configuration.computeUnits = MLComputeUnitsCPUOnly; break;
            case COREML_COMPUTE_CPU_AND_GPU: configuration.computeUnits = MLComputeUnitsCPUAndGPU; break;
            case COREML_COMPUTE_CPU_AND_NEURAL_ENGINE:
                if (@available(macOS 13.0, iOS 16.0, *)) { configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine; break; }
                configuration.computeUnits = MLComputeUnitsAll;
                break;
            default: configuration.computeUnits = MLComputeUnitsAll; break;
        }
        NSError* error = nil;
        MLModel* loaded = [MLModel modelWithContentsOfURL:compiled configuration:configuration error:&error];
        if (!loaded) {
            if (temporary) [[NSFileManager defaultManager] removeItemAtURL:temporary error:nil];
            set_error(std::string("CoreML could not load ") + path + ": " + describe(error));
            return nullptr;
        }
        auto* model = new CoremlModel();
        model->model = loaded;
        model->compiled = temporary;
        if (!features_of(loaded.modelDescription.inputDescriptionsByName, "input", &model->inputs) ||
            !features_of(loaded.modelDescription.outputDescriptionsByName, "output", &model->outputs)) {
            coreml_model_free(model);
            return nullptr;
        }
        return model;
    }
}

void coreml_model_free(CoremlModel* model) {
    if (!model) return;
    {
        std::lock_guard<std::mutex> guard(model->lock);
        @autoreleasepool {
            model->model = nil;
            if (model->compiled) [[NSFileManager defaultManager] removeItemAtURL:model->compiled error:nil];
            model->compiled = nil;
        }
    }
    delete model;
}

int32_t coreml_model_num_inputs(CoremlModel* model) {
    if (!model) { set_error("no model"); return -1; }
    return (int32_t)model->inputs.size();
}

int32_t coreml_model_num_outputs(CoremlModel* model) {
    if (!model) { set_error("no model"); return -1; }
    return (int32_t)model->outputs.size();
}

int32_t coreml_model_input(CoremlModel* model, size_t index, const char** name, int32_t* dtype, int64_t* shape,
                           size_t shape_cap, size_t* ndim) {
    if (!model) { set_error("no model"); return -1; }
    return describe_feature(model->inputs, index, name, dtype, shape, shape_cap, ndim);
}

int32_t coreml_model_output(CoremlModel* model, size_t index, const char** name, int32_t* dtype, int64_t* shape,
                            size_t shape_cap, size_t* ndim) {
    if (!model) { set_error("no model"); return -1; }
    return describe_feature(model->outputs, index, name, dtype, shape, shape_cap, ndim);
}

CoremlOutputs* coreml_model_run(CoremlModel* model, size_t n_inputs, const char* const* names, const void* const* data,
                                const int32_t* dtypes, const int64_t* const* shapes, const size_t* ndims) {
    if (!model) { set_error("no model"); return nullptr; }
    std::lock_guard<std::mutex> guard(model->lock);
    if (n_inputs != model->inputs.size()) {
        set_error("the model takes " + std::to_string(model->inputs.size()) + " inputs, got " + std::to_string(n_inputs));
        return nullptr;
    }
    @autoreleasepool {
        NSMutableDictionary<NSString*, MLFeatureValue*>* features = [NSMutableDictionary dictionary];
        for (size_t i = 0; i < n_inputs; i++) {
            std::string name = names ? std::string(names[i]) : model->inputs[i].name;
            auto spec = std::find_if(model->inputs.begin(), model->inputs.end(), [&](const Feature& f) { return f.name == name; });
            if (spec == model->inputs.end()) { set_error("the model has no input '" + name + "'"); return nullptr; }
            MLMultiArrayDataType type;
            size_t element = 0;
            if (!type_of(dtypes[i], &type, &element)) {
                set_error("input '" + name + "': dtype code " + std::to_string(dtypes[i]) + " is not one CoreML takes (int32, float16, float32, float64)");
                return nullptr;
            }
            if (spec->dtype >= 0 && spec->dtype != dtypes[i]) {
                set_error("input '" + name + "' takes dtype code " + std::to_string(spec->dtype) + ", got " + std::to_string(dtypes[i]));
                return nullptr;
            }
            NSMutableArray<NSNumber*>* shape = [NSMutableArray arrayWithCapacity:ndims[i]];
            NSMutableArray<NSNumber*>* strides = [NSMutableArray arrayWithCapacity:ndims[i]];
            std::vector<int64_t> stride(ndims[i], 1);
            for (size_t d = ndims[i]; d-- > 1;) stride[d - 1] = stride[d] * shapes[i][d];
            for (size_t d = 0; d < ndims[i]; d++) {
                [shape addObject:@(shapes[i][d])];
                [strides addObject:@(stride[d])];
            }
            NSError* error = nil;
            MLMultiArray* array = [[MLMultiArray alloc] initWithDataPointer:(void*)data[i] shape:shape dataType:type
                                                                   strides:strides deallocator:nil error:&error];
            if (!array) { set_error("input '" + name + "': " + describe(error)); return nullptr; }
            features[[NSString stringWithUTF8String:name.c_str()]] = [MLFeatureValue featureValueWithMultiArray:array];
        }
        NSError* error = nil;
        MLDictionaryFeatureProvider* provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:features error:&error];
        if (!provider) { set_error("inputs: " + describe(error)); return nullptr; }
        id<MLFeatureProvider> result = [model->model predictionFromFeatures:provider error:&error];
        if (!result) { set_error("CoreML prediction failed: " + describe(error)); return nullptr; }

        auto* outputs = new CoremlOutputs();
        for (const Feature& spec : model->outputs) {
            MLMultiArray* array = [result featureValueForName:[NSString stringWithUTF8String:spec.name.c_str()]].multiArrayValue;
            if (!array) {
                delete outputs;
                set_error("output '" + spec.name + "' is not a multi-array");
                return nullptr;
            }
            CoremlOutputs::Output out;
            out.name = spec.name;
            const int32_t code = code_of(array.dataType);
            MLMultiArrayDataType ignored;
            size_t element = 0;
            if (code < 0 || !type_of(code, &ignored, &element)) {
                delete outputs;
                set_error("output '" + spec.name + "' has a data type this runtime does not read");
                return nullptr;
            }
            out.dtype = code == kFloat16 ? kFloat32 : code;
            std::vector<int64_t> stride;
            int64_t count = 1;
            for (NSNumber* size in array.shape) { out.shape.push_back([size longLongValue]); count *= [size longLongValue]; }
            for (NSNumber* s in array.strides) stride.push_back([s longLongValue]);
            out.bytes.resize((size_t)count * (code == kFloat16 ? 4 : element));
            const size_t rank = out.shape.size();
            // A block captures C++ objects as const copies: it writes through a pointer and reads its own copies
            uint8_t* dest = out.bytes.data();
            const std::vector<int64_t> dims = out.shape;
            // Strided to row-major, element by element: an output may be padded or laid out otherwise
            [array getBytesWithHandler:^(const void* bytes, NSInteger) {
                const auto* base = static_cast<const uint8_t*>(bytes);
                std::vector<int64_t> index(rank, 0);
                for (int64_t k = 0; k < count; k++) {
                    int64_t offset = 0;
                    for (size_t d = 0; d < rank; d++) offset += index[d] * stride[d];
                    const uint8_t* from = base + offset * (int64_t)element;
                    if (code == kFloat16) {
                        uint16_t h;
                        std::memcpy(&h, from, 2);
                        float f = half_to_float(h);
                        std::memcpy(dest + k * 4, &f, 4);
                    } else {
                        std::memcpy(dest + k * (int64_t)element, from, element);
                    }
                    for (size_t d = rank; d-- > 0;) {
                        if (++index[d] < dims[d]) break;
                        index[d] = 0;
                    }
                }
            }];
            outputs->outputs.push_back(std::move(out));
        }
        return outputs;
    }
}

size_t coreml_outputs_count(const CoremlOutputs* outputs) { return outputs ? outputs->outputs.size() : 0; }

int32_t coreml_outputs_get(const CoremlOutputs* outputs, size_t index, const char** name, int32_t* dtype,
                           const int64_t** shape, size_t* ndim, const void** data, size_t* nbytes) {
    if (!outputs || index >= outputs->outputs.size()) { set_error("output index out of range"); return -1; }
    const auto& out = outputs->outputs[index];
    if (name) *name = out.name.c_str();
    if (dtype) *dtype = out.dtype;
    if (shape) *shape = out.shape.data();
    if (ndim) *ndim = out.shape.size();
    if (data) *data = out.bytes.data();
    if (nbytes) *nbytes = out.bytes.size();
    return 0;
}

void coreml_outputs_free(CoremlOutputs* outputs) { delete outputs; }

size_t coreml_last_error(char* buf, size_t cap) {
    if (buf && cap > 0) {
        size_t n = std::min(cap - 1, g_error.size());
        std::memcpy(buf, g_error.data(), n);
        buf[n] = '\0';
    }
    return g_error.size();
}

}  // extern "C"
