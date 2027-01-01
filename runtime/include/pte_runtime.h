/*
 * pte_runtime: runs ExecuTorch programs (.pte, with optional .ptd weight files) for the JVM.
 *
 * This header is the only boundary between the C++ runtime and Kotlin. The JVM's foreign function API
 * (java.lang.foreign) can only call C symbols, so these few functions are exported with C linkage; the API
 * itself (tensors, models, conversions) lives in Kotlin.
 *
 * Ownership:
 *   pte_model_load   -> release with pte_model_free
 *   pte_model_run    -> release with pte_outputs_free
 * Errors: a function returns NULL or a negative status, and the message is kept per thread for pte_last_error.
 * Threads: one model can be called from several threads; runs on one model are serialised, since an ExecuTorch
 * method reuses its planned memory between calls. A model runs on the number of CPU threads it was loaded with; ExecuTorch
 * has one pool of them for the process, so a run of a model with another number waits for the runs going on.
 *
 * dtype codes are ExecuTorch's ScalarType numbers:
 *   0 uint8, 1 int8, 2 int16, 3 int32, 4 int64, 5 float16, 6 float32, 7 float64, 11 bool, 15 bfloat16.
 */
#ifndef PTE_RUNTIME_H
#define PTE_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define PTE_API __declspec(dllexport)
#else
#define PTE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PteModel PteModel;
typedef struct PteOutputs PteOutputs;

/* Loads a .pte program. ptd_paths lists the .ptd files holding its external weights (n_ptd may be 0).
 * The file is memory-mapped; methods are loaded on first use. Returns NULL on failure. */
PTE_API PteModel* pte_model_load(const char* pte_path, const char* const* ptd_paths, size_t n_ptd);

/* The same, on `threads` CPU threads: 0 is the default, as many as the processor has fast cores, and more than it has cores
 * counts as all of them. With a packed_path, which may be NULL, its weights are bounded too: the copies XNNPACK packs for
 * itself go to that file, of less than 256 characters, and are mapped from it, so the system drops them when it needs the memory and reads them again. A complete
 * file of an earlier load is used as it is. Every method is then loaded here. ExecuTorch packs into memory when it can't use
 * the file, and doesn't say so: pte_model_packed tells. The disk must have room for the file: a write into the mapping
 * without it ends the process. */
PTE_API PteModel* pte_model_load_with(const char* pte_path, const char* const* ptd_paths, size_t n_ptd,
                                      const char* packed_path, int32_t threads);

/* The CPU threads the model runs on, or -1 on error. */
PTE_API int32_t pte_model_threads(PteModel* model);

/* Where the packed weights of a model loaded with a packed_path are, in bytes: mapped from the file, in memory
 * since the file couldn't be used, and packed again into memory since the file holds them for another runtime or
 * processor. Returns the errno ExecuTorch met with the file, 0 for none, or -1 on error. */
PTE_API int32_t pte_model_packed(PteModel* model, int64_t* mapped, int64_t* in_memory, int64_t* again);

/* Loads a .pte made for MLX (amieconv/mlx.py), which runs on the GPU of a Mac with Apple silicon. Only libpte_mlx_runtime can:
 * libpte_runtime, which every other system has, answers NULL. Its keys and values are kept beside the program, for `capacity`
 * tokens at most, and grow with the text; 0 is what the program was made for. A run whose positions (its second input) start at
 * an earlier one than it has read up to goes on from there, and one that starts at 0 is a new text. One run reads as many tokens
 * as its method get_max_seq_len says, 512 or fewer. */
PTE_API PteModel* pte_model_load_mlx(const char* pte_path, const char* const* ptd_paths, size_t n_ptd, int32_t capacity);

/* The tokens a model of pte_model_load_mlx keeps at most, 0 for one that keeps none or runs on the CPU, or -1 on error. */
PTE_API int32_t pte_model_capacity(PteModel* model);

/* What MLX runs on, as "name=value" lines: chip ("Apple M5"), architecture ("applegpu_g17g"), neural_accelerators (1 when its
 * matrices are multiplied there: an M5 or later, on macOS 26.2 or later), bfloat16 (1 when the GPU computes in it itself: an M3 or
 * later), and the bytes in active_memory and cache_memory. Copied into buf as pte_last_error does; 0 without MLX or a GPU for it. */
PTE_API size_t pte_mlx_device(char* buf, size_t cap);

PTE_API void pte_model_free(PteModel* model);

/* Number of methods in the program, and the name of method `index`. The name pointer stays valid until
 * pte_model_free. Return -1 / NULL on error. */
PTE_API int32_t pte_model_num_methods(PteModel* model);
PTE_API const char* pte_model_method_name(PteModel* model, size_t index);

/* Number of inputs / outputs of a method. Returns -1 on error. */
PTE_API int32_t pte_method_num_inputs(PteModel* model, const char* method);
PTE_API int32_t pte_method_num_outputs(PteModel* model, const char* method);

/* Describes input / output `index` of a method. *is_tensor is 0 for non-tensor values (ints, floats, bools),
 * in which case dtype and shape are not set. shape receives up to shape_cap sizes; *ndim is the full rank.
 * Returns 0, or -1 on error. */
PTE_API int32_t pte_method_input(PteModel* model, const char* method, size_t index,
                          int32_t* is_tensor, int32_t* dtype, int64_t* shape, size_t shape_cap, size_t* ndim);
PTE_API int32_t pte_method_output(PteModel* model, const char* method, size_t index,
                           int32_t* is_tensor, int32_t* dtype, int64_t* shape, size_t shape_cap, size_t* ndim);

/* Runs a method on n_inputs tensors. Input i is data[i], laid out row-major with dtypes[i] and the
 * ndims[i] sizes at shapes[i]. Inputs are read in place and not kept after the call.
 * Returns the outputs, copied out of the program's memory, or NULL on error. */
PTE_API PteOutputs* pte_model_run(PteModel* model, const char* method, size_t n_inputs,
                            const void* const* data, const int32_t* dtypes,
                            const int64_t* const* shapes, const size_t* ndims);

PTE_API size_t pte_outputs_count(const PteOutputs* outputs);

/* Output `index`. Scalars (int, float, bool outputs) come back as rank-0 tensors.
 * The pointers stay valid until pte_outputs_free. Returns 0, or -1 on error. */
PTE_API int32_t pte_outputs_get(const PteOutputs* outputs, size_t index, int32_t* dtype,
                         const int64_t** shape, size_t* ndim, const void** data, size_t* nbytes);

PTE_API void pte_outputs_free(PteOutputs* outputs);

/* Copies this thread's last error into buf (NUL-terminated, truncated to cap). Returns its full length. */
PTE_API size_t pte_last_error(char* buf, size_t cap);

/* The ExecuTorch version this runtime was built from, e.g. "1.2.0". */
PTE_API const char* pte_runtime_version(void);

#ifdef __cplusplus
}
#endif

#endif /* PTE_RUNTIME_H */
