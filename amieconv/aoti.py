"""The one place where an ExportedProgram is compiled to an AOTInductor package, in AOTI4onnx's environment."""
import os
import platform
from contextlib import contextmanager


@contextmanager
def _for_this_python():
    """On a Mac, clang compiles for the architecture of this Python and its libtorch. AOTInductor names none to it, and it
    then follows what started it: in a terminal under Rosetta an arm64 Python got an x86_64 library it can't load.
    CCC_OVERRIDE_OPTIONS is clang's own way to add arguments ("+"); its "#" keeps clang from printing them. AOTI4onnx,
    which runs without this package too, does the same in onnx_aoti.py."""
    name = "CCC_OVERRIDE_OPTIONS"
    if platform.system() != "Darwin" or name in os.environ:
        yield
        return
    os.environ[name] = f"# +-arch +{platform.machine()}"
    try:
        yield
    finally:
        del os.environ[name]


def compile_package(exported, output: str) -> None:
    import torch

    with torch.no_grad(), _for_this_python():
        torch._inductor.aoti_compile_and_package(exported, package_path=output)
