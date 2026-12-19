package modelrt.runtime

import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemorySegment
import java.lang.foreign.SymbolLookup
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_BYTE
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.foreign.ValueLayout.JAVA_LONG
import java.lang.invoke.MethodHandle
import java.nio.file.Path

public class NativeRuntimeException(message: String) : RuntimeException(message)

/**
 * The functions of libpte_runtime (runtime/include/pte_runtime.h), bound with the JVM's foreign function
 * API. Only [ExecuTorchRuntime] and [Model] call these; size_t is 64-bit on every supported platform.
 */
internal class NativeRuntime(val libraryPath: Path) {
    private val linker = Linker.nativeLinker()
    private val lookup = SymbolLookup.libraryLookup(libraryPath, Arena.global())

    val load = bind("pte_model_load", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_LONG))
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
    private val lastErrorHandle = bind("pte_last_error", FunctionDescriptor.of(JAVA_LONG, ADDRESS, JAVA_LONG))
    private val versionHandle = bind("pte_runtime_version", FunctionDescriptor.of(ADDRESS))

    val version: String =
        (versionHandle.invokeWithArguments() as MemorySegment).reinterpret(Long.MAX_VALUE).getString(0L)

    private fun bind(name: String, descriptor: FunctionDescriptor): MethodHandle {
        val symbol = lookup.find(name).orElseThrow {
            NativeRuntimeException("$libraryPath has no $name; rebuild it with runtime/build.sh")
        }
        return linker.downcallHandle(symbol, descriptor)
    }

    /** The calling thread's last native error. Must be read on the thread whose call failed. */
    fun lastError(): String = Arena.ofConfined().use { arena ->
        val capacity = 8192L
        val buffer = arena.allocate(JAVA_BYTE, capacity)
        lastErrorHandle.invokeWithArguments(buffer, capacity)
        buffer.getString(0L)
    }

    fun fail(): Nothing = throw NativeRuntimeException(lastError())
}
