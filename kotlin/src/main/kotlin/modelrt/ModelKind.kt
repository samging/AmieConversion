package modelrt

import modelrt.runtime.AotiModel
import java.nio.file.Files
import java.nio.file.Path

/** The model files of this library, told apart by extension, and an ExportedProgram from an AOTInductor package by content. */
public enum class ModelKind(public val label: String) {
    ONNX("ONNX"),
    /** torch.export's ExportedProgram, the format the converters share */
    PROGRAM("an ExportedProgram (.pt2)"),
    /** An AOTInductor package, compiled for libtorch */
    AOTI("an AOTInductor package (.pt2)"),
    /** An ExecuTorch program; its weights in a .ptd beside it */
    PTE("ExecuTorch (.pte)"),
    /** A CoreML model: .mlpackage, .mlmodel or a compiled .mlmodelc */
    COREML("CoreML (.mlpackage)"),
    /** TorchScript (torch.jit.save): digested and run as a reference in PyTorch, not converted here */
    TORCHSCRIPT("TorchScript (.pt)");

    override fun toString(): String = label

    public companion object {
        /** What [path] is; null for a file this library neither converts nor runs. */
        public fun of(path: Path): ModelKind? {
            val name = path.fileName?.toString()?.lowercase() ?: return null
            return when (name.substringAfterLast('.', "")) {
                "onnx" -> ONNX
                "pt2" -> if (Files.isRegularFile(path) && AotiModel.isPackage(path)) AOTI else PROGRAM
                "pte" -> PTE
                "mlpackage", "mlmodel", "mlmodelc" -> COREML
                "pt", "pth", "torchscript" -> TORCHSCRIPT
                else -> null
            }
        }
    }
}
