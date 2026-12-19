/*
 * aoti_runtime: runs AOTInductor packages (the .pt2 that AOTI4onnx --format aoti writes) for the JVM, on libtorch.
 *
 * A library of its own, libaoti_runtime, apart from libpte_runtime: it links libtorch dynamically (from the torch
 * of AOTI4onnx's environment, the one that compiled the packages), where libpte_runtime has no dependency at all.
 *
 * Ownership:
 *   aotirt_model_load -> release with aotirt_model_free
 *   aotirt_model_run  -> release with aotirt_outputs_free
 * Errors: a function returns NULL or a negative status, and the message is kept per thread for aotirt_last_error.
 * Threads: one model can be called from several threads; it runs as many calls at once as it has runners.
 *
 * dtype codes are ExecuTorch's ScalarType numbers, which are libtorch's too:
 *   0 uint8, 1 int8, 2 int16, 3 int32, 4 int64, 5 float16, 6 float32, 7 float64, 11 bool, 15 bfloat16.
 */
#ifndef AOTI_RUNTIME_H
#define AOTI_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#define AOTIRT_API __attribute__((visibility("default")))

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AotiModel AotiModel;
typedef struct AotiOutputs AotiOutputs;

/* Loads an AOTInductor package. model_name is the model in the package (NULL: "model", the one AOTI4onnx writes);
 * num_runners is how many calls may run at once (0 is 1). Returns NULL on failure. */
AOTIRT_API AotiModel* aotirt_model_load(const char* package_path, const char* model_name, size_t num_runners);

AOTIRT_API void aotirt_model_free(AotiModel* model);

/* Runs the model on n_inputs tensors. Input i is data[i], row-major with dtypes[i] and the ndims[i] sizes at
 * shapes[i]; it is read in place and not kept after the call. Returns the outputs, copied, or NULL on error. */
AOTIRT_API AotiOutputs* aotirt_model_run(AotiModel* model, size_t n_inputs, const void* const* data,
                                         const int32_t* dtypes, const int64_t* const* shapes, const size_t* ndims);

AOTIRT_API size_t aotirt_outputs_count(const AotiOutputs* outputs);

/* Output `index`. The pointers stay valid until aotirt_outputs_free. Returns 0, or -1 on error. */
AOTIRT_API int32_t aotirt_outputs_get(const AotiOutputs* outputs, size_t index, int32_t* dtype, const int64_t** shape,
                                      size_t* ndim, const void** data, size_t* nbytes);

AOTIRT_API void aotirt_outputs_free(AotiOutputs* outputs);

/* Copies this thread's last error into buf (NUL-terminated, truncated to cap). Returns its full length. */
AOTIRT_API size_t aotirt_last_error(char* buf, size_t cap);

/* The libtorch version this runtime was built against, e.g. "2.11.0". */
AOTIRT_API const char* aotirt_runtime_version(void);

#ifdef __cplusplus
}
#endif

#endif /* AOTI_RUNTIME_H */
