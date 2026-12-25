"""AmieConversion's own Python: what the converters are used for, not the converters.

AOTI4onnx, pt2Topte and pt2ToMlmodel only convert. This package calls them as libraries, each in its own environment,
through one long-lived worker per environment (worker.py) that the Kotlin library talks to:

    digest.py     what a model file is: its format's version, inputs, outputs, operators (no weights loaded)
    export.py     ONNX -> ExportedProgram / AOTInductor, with the inputs the rules chose (AOTI4onnx)
    lower.py      ExportedProgram -> .pte + .ptd (pt2Topte), ExportedProgram -> .mlpackage (pt2ToMlmodel)
    merge.py      several ONNX models merged into one graph (onnx.compose)
    reference.py  an ExportedProgram or TorchScript model run in PyTorch, to check what was converted from it
    tensors.py    tensors passed as raw files between the JVM and Python

The rules (which inputs, which shapes, which runtime) are decided in Kotlin (modelrt.plan) from a digest; nothing in
here decides, it does what it is told and says what went wrong.
"""
