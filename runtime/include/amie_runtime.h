/*
 * amie_runtime: runs ExecuTorch programs (.pte, with optional .ptd weight files) for the JVM.
 *
 * This header is the only boundary between the C++ runtime and Kotlin. The JVM's foreign function API
 * (java.lang.foreign) can only call C symbols, so these few functions are exported with C linkage; the API
 * itself (tensors, models, conversions) lives in Kotlin.
 *
 * Ownership:
 *   amie_model_load   -> release with amie_model_free
 *   amie_model_run    -> release with amie_outputs_free
 * Errors: a function returns NULL or a negative status, and the message is kept per thread for amie_last_error.
 * Threads: one model can be called from several threads; runs on one model are serialised, since an ExecuTorch
 * method reuses its planned memory between calls.
 *
 * dtype codes are ExecuTorch's ScalarType numbers:
 *   0 uint8, 1 int8, 2 int16, 3 int32, 4 int64, 5 float16, 6 float32, 7 float64, 11 bool, 15 bfloat16.
 */
#ifndef AMIE_RUNTIME_H
#define AMIE_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define AMIE_API __declspec(dllexport)
#else
#define AMIE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AmieModel AmieModel;
typedef struct AmieOutputs AmieOutputs;

/* Loads a .pte program. ptd_paths lists the .ptd files holding its external weights (n_ptd may be 0).
 * The file is memory-mapped; methods are loaded on first use. Returns NULL on failure. */
AMIE_API AmieModel* amie_model_load(const char* pte_path, const char* const* ptd_paths, size_t n_ptd);

AMIE_API void amie_model_free(AmieModel* model);

/* Number of methods in the program, and the name of method `index`. The name pointer stays valid until
 * amie_model_free. Return -1 / NULL on error. */
AMIE_API int32_t amie_model_num_methods(AmieModel* model);
AMIE_API const char* amie_model_method_name(AmieModel* model, size_t index);

/* Number of inputs / outputs of a method. Returns -1 on error. */
AMIE_API int32_t amie_method_num_inputs(AmieModel* model, const char* method);
AMIE_API int32_t amie_method_num_outputs(AmieModel* model, const char* method);

/* Describes input / output `index` of a method. *is_tensor is 0 for non-tensor values (ints, floats, bools),
 * in which case dtype and shape are not set. shape receives up to shape_cap sizes; *ndim is the full rank.
 * Returns 0, or -1 on error. */
AMIE_API int32_t amie_method_input(AmieModel* model, const char* method, size_t index,
                          int32_t* is_tensor, int32_t* dtype, int64_t* shape, size_t shape_cap, size_t* ndim);
AMIE_API int32_t amie_method_output(AmieModel* model, const char* method, size_t index,
                           int32_t* is_tensor, int32_t* dtype, int64_t* shape, size_t shape_cap, size_t* ndim);

/* Runs a method on n_inputs tensors. Input i is data[i], laid out row-major with dtypes[i] and the
 * ndims[i] sizes at shapes[i]. Inputs are read in place and not kept after the call.
 * Returns the outputs, copied out of the program's memory, or NULL on error. */
AMIE_API AmieOutputs* amie_model_run(AmieModel* model, const char* method, size_t n_inputs,
                            const void* const* data, const int32_t* dtypes,
                            const int64_t* const* shapes, const size_t* ndims);

AMIE_API size_t amie_outputs_count(const AmieOutputs* outputs);

/* Output `index`. Scalars (int, float, bool outputs) come back as rank-0 tensors.
 * The pointers stay valid until amie_outputs_free. Returns 0, or -1 on error. */
AMIE_API int32_t amie_outputs_get(const AmieOutputs* outputs, size_t index, int32_t* dtype,
                         const int64_t** shape, size_t* ndim, const void** data, size_t* nbytes);

AMIE_API void amie_outputs_free(AmieOutputs* outputs);

/* Copies this thread's last error into buf (NUL-terminated, truncated to cap). Returns its full length. */
AMIE_API size_t amie_last_error(char* buf, size_t cap);

/* The ExecuTorch version this runtime was built from, e.g. "1.2.0". */
AMIE_API const char* amie_runtime_version(void);

#ifdef __cplusplus
}
#endif

#endif /* AMIE_RUNTIME_H */
