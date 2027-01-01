package modelrt.runtime

import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.foreign.ValueLayout.JAVA_LONG
import java.nio.file.Path

public class NativeRuntimeException(message: String) : RuntimeException(message)

/**
 * The ExecuTorch functions of libpte_runtime (runtime/include/pte_runtime.h), bound with the JVM's foreign function
 * API. Only [ExecuTorchRuntime] and [Model] call these; size_t is 64-bit on every supported platform.
 */
internal class NativeRuntime(libraryPath: Path) :
    NativeLibrary(libraryPath, "pte_last_error", "rebuild it with runtime/build.sh") {
    val load = bind("pte_model_load_with", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, JAVA_INT))
    val threads = bind("pte_model_threads", FunctionDescriptor.of(JAVA_INT, ADDRESS))
    val packed = bind("pte_model_packed", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS))
    /** Of a model on MLX only ([MlxRuntime]): a library of before it is without */
    val capacity by lazy { bind("pte_model_capacity", FunctionDescriptor.of(JAVA_INT, ADDRESS)) }
    val free = bind("pte_model_free", FunctionDescriptor.ofVoid(ADDRESS))
    val numMethods = bind("pte_model_num_methods", FunctionDescriptor.of(JAVA_INT, ADDRESS))
    val methodName = bind("pte_model_method_name", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG))
    val numInputs = bind("pte_method_num_inputs", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS))
    val numOutputs = bind("pte_method_num_outputs", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS))
    private val valueDescriptor =
        FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS)
    val input = bind("pte_method_input", valueDescriptor)
    val output = bind("pte_method_output", valueDescriptor)
    val run = bind(
        "pte_model_run",
        FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, ADDRESS, ADDRESS, ADDRESS),
    )
    val outputsCount = bind("pte_outputs_count", FunctionDescriptor.of(JAVA_LONG, ADDRESS))
    val outputsGet = bind(
        "pte_outputs_get",
        FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS),
    )
    val outputsFree = bind("pte_outputs_free", FunctionDescriptor.ofVoid(ADDRESS))
    private val versionHandle = bind("pte_runtime_version", FunctionDescriptor.of(ADDRESS))

    val version: String = string(versionHandle.invokeWithArguments() as MemorySegment)
}
