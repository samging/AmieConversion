/*
 * Smoke test for the runtime, through the same C functions Kotlin calls.
 * Loads a .pte (and its .ptd files), prints the signature of "forward", runs it on inputs filled with 0.5
 * (float inputs only) and prints the first values of each output.
 *
 * Usage: amie_run model.pte [weights.ptd ...]
 */
#include <stdio.h>
#include <stdlib.h>

#include "amie_runtime.h"

static int report(const char* what) {
    char message[2048];
    amie_last_error(message, sizeof message);
    fprintf(stderr, "%s failed: %s\n", what, message);
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.pte [weights.ptd ...]\n", argv[0]);
        return 2;
    }
    printf("runtime: ExecuTorch %s\n", amie_runtime_version());
    AmieModel* model = amie_model_load(argv[1], (const char* const*)(argv + 2), (size_t)(argc - 2));
    if (!model) return report("load");

    int32_t n_in = amie_method_num_inputs(model, "forward");
    if (n_in < 0) return report("num_inputs");

    void** data = calloc((size_t)n_in, sizeof(void*));
    int32_t* dtypes = calloc((size_t)n_in, sizeof(int32_t));
    int64_t** shapes = calloc((size_t)n_in, sizeof(int64_t*));
    size_t* ndims = calloc((size_t)n_in, sizeof(size_t));

    for (int32_t i = 0; i < n_in; ++i) {
        int32_t is_tensor = 0;
        shapes[i] = calloc(16, sizeof(int64_t));
        if (amie_method_input(model, "forward", (size_t)i, &is_tensor, &dtypes[i], shapes[i], 16, &ndims[i]) != 0)
            return report("input meta");
        if (!is_tensor || dtypes[i] != 6) {
            fprintf(stderr, "input %d is not a float32 tensor; amie_run only feeds float32\n", i);
            return 1;
        }
        size_t numel = 1;
        printf("input %d: float32 [", i);
        for (size_t d = 0; d < ndims[i]; ++d) {
            numel *= (size_t)shapes[i][d];
            printf("%s%lld", d ? ", " : "", (long long)shapes[i][d]);
        }
        printf("]\n");
        float* values = malloc(numel * sizeof(float));
        for (size_t k = 0; k < numel; ++k) values[k] = 0.5f;
        data[i] = values;
    }

    AmieOutputs* outputs = amie_model_run(model, "forward", (size_t)n_in, (const void* const*)data, dtypes,
                                          (const int64_t* const*)shapes, ndims);
    if (!outputs) return report("run");

    for (size_t i = 0; i < amie_outputs_count(outputs); ++i) {
        int32_t dtype;
        const int64_t* shape;
        size_t ndim, nbytes;
        const void* values;
        amie_outputs_get(outputs, i, &dtype, &shape, &ndim, &values, &nbytes);
        printf("output %zu: dtype %d [", i, dtype);
        for (size_t d = 0; d < ndim; ++d) printf("%s%lld", d ? ", " : "", (long long)shape[d]);
        printf("]");
        if (dtype == 6) {
            const float* f = values;
            printf(" values:");
            for (size_t k = 0; k < nbytes / 4 && k < 5; ++k) printf(" %.6f", f[k]);
        }
        printf("\n");
    }

    amie_outputs_free(outputs);
    for (int32_t i = 0; i < n_in; ++i) {
        free(data[i]);
        free(shapes[i]);
    }
    free(data);
    free(dtypes);
    free(shapes);
    free(ndims);
    amie_model_free(model);
    return 0;
}
