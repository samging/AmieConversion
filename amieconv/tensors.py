"""Tensors between the JVM and Python: raw little-endian files, described by {"path", "dtype", "shape"}."""
import numpy as np
import torch

_NUMPY = {
    "float32": np.float32, "float64": np.float64, "float16": np.float16,
    "int64": np.int64, "int32": np.int32, "int16": np.int16, "int8": np.int8, "uint8": np.uint8, "bool": np.bool_,
}


def read(spec: dict) -> torch.Tensor:
    array = np.fromfile(spec["path"], dtype=np.dtype(_NUMPY[spec["dtype"]]).newbyteorder("<"))
    return torch.from_numpy(array.reshape(spec["shape"]).copy())


def write(tensor: torch.Tensor, path: str) -> dict:
    t = tensor.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        t = t.to(torch.float32)
    dtype = str(t.dtype).removeprefix("torch.")
    if dtype not in _NUMPY:
        raise TypeError(f"an output of {dtype} can't be passed back")
    t.numpy().astype(np.dtype(_NUMPY[dtype]).newbyteorder("<")).tofile(path)
    return {"path": path, "dtype": dtype, "shape": list(t.shape)}


def outputs(value) -> list:
    """A model's answer as a flat list of tensors."""
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in outputs(v)]
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in outputs(v)]
    return []
