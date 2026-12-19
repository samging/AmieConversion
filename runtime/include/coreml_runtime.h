/*
 * coreml_runtime: runs CoreML models (.mlpackage, .mlmodel or a compiled .mlmodelc) for the JVM. Built into
 * libpte_runtime on Apple platforms only, next to the ExecuTorch runtime, behind the same kind of C API.
 *
 * Ownership:
 *   coreml_model_load -> release with coreml_model_free
 *   coreml_model_run  -> release with coreml_outputs_free
 * Errors: a function returns NULL or a negative status, and the message is kept per thread for coreml_last_error.
 * Threads: one model can be called from several threads; runs on one model are serialised.
 *
 * Inputs and outputs are CoreML features, listed by name in sorted order. Only multi-array features are taken.
 * dtype codes are ExecuTorch's ScalarType numbers: 3 int32, 5 float16, 6 float32, 7 float64. A float16 output is
 * returned as float32.
 */
#ifndef COREML_RUNTIME_H
#define COREML_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#define COREML_API __attribute__((visibility("default")))

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CoremlModel CoremlModel;
typedef struct CoremlOutputs CoremlOutputs;

/* Where CoreML may run the model. */
enum {
    COREML_COMPUTE_ALL = 0,
    COREML_COMPUTE_CPU_ONLY = 1,
    COREML_COMPUTE_CPU_AND_GPU = 2,
    COREML_COMPUTE_CPU_AND_NEURAL_ENGINE = 3,
};

/* Loads a model. An .mlpackage or .mlmodel is compiled first, into a temporary .mlmodelc that coreml_model_free
 * deletes; an .mlmodelc is loaded as it is. Returns NULL on failure. */
COREML_API CoremlModel* coreml_model_load(const char* path, int32_t compute_units);

COREML_API void coreml_model_free(CoremlModel* model);

/* Number of input / output features. Returns -1 on error. */
COREML_API int32_t coreml_model_num_inputs(CoremlModel* model);
COREML_API int32_t coreml_model_num_outputs(CoremlModel* model);

/* Describes input / output feature `index`: its name (valid until coreml_model_free), dtype, and shape (up to
 * shape_cap sizes; *ndim is the full rank, 0 when the model does not declare one). Returns 0, or -1 on error. */
COREML_API int32_t coreml_model_input(CoremlModel* model, size_t index, const char** name, int32_t* dtype,
                                      int64_t* shape, size_t shape_cap, size_t* ndim);
COREML_API int32_t coreml_model_output(CoremlModel* model, size_t index, const char** name, int32_t* dtype,
                                       int64_t* shape, size_t shape_cap, size_t* ndim);

/* Runs the model on n_inputs multi-arrays. names[i] names input i; with names NULL, input i is the model's input
 * `i` in sorted order. data[i] is laid out row-major with dtypes[i] and the ndims[i] sizes at shapes[i]; it is read
 * in place and not kept after the call. Returns every output, copied, or NULL on error. */
COREML_API CoremlOutputs* coreml_model_run(CoremlModel* model, size_t n_inputs, const char* const* names,
                                           const void* const* data, const int32_t* dtypes,
                                           const int64_t* const* shapes, const size_t* ndims);

COREML_API size_t coreml_outputs_count(const CoremlOutputs* outputs);

/* Output `index`, in the model's sorted output order. The pointers stay valid until coreml_outputs_free.
 * Returns 0, or -1 on error. */
COREML_API int32_t coreml_outputs_get(const CoremlOutputs* outputs, size_t index, const char** name, int32_t* dtype,
                                      const int64_t** shape, size_t* ndim, const void** data, size_t* nbytes);

COREML_API void coreml_outputs_free(CoremlOutputs* outputs);

/* Copies this thread's last error into buf (NUL-terminated, truncated to cap). Returns its full length. */
COREML_API size_t coreml_last_error(char* buf, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* COREML_RUNTIME_H */
