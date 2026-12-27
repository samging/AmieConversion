"""A big model's weights kept on disk while it is exported and lowered, for a computer with less memory than they take.

torch.export and ExecuTorch hold them in memory, several times over: the ExportedProgram is read whole, the lowering copies
each part's weights before it works on it, and what it wrote for the .pte is kept as bytes until the end. In [paged] they
are pages of files instead, which the system reads when they are used and drops when it needs the memory:

    .pt2       its weights are mapped, not read
    copies     a copy of a program shares its weights (nothing here writes into them)
    lowered    each weight goes to a file of its own in [folder] as soon as it is made, and is mapped from there

and the program's weights leave the .pte for .ptd files of up to [SHARD] bytes ([sharded]), which the runtime maps too.
The numbers are the same to the bit; only where they wait is another.
"""

import contextlib
import hashlib
import mmap
import os
import struct
from pathlib import Path

#: The most of a model's weights in one .ptd, as in one safetensors of [ggufs]; a tensor is never cut
SHARD = 1024 ** 3
#: What is smaller stays in memory, or in the .pte
SMALL = 64 * 1024


class Pages:
    """Bytes written to files in [folder], each given back mapped; [folder] is the caller's to remove"""

    def __init__(self, folder: Path):
        self.folder, self.count = folder, 0
        folder.mkdir(parents=True, exist_ok=True)

    def keep(self, data) -> memoryview:
        path = self.folder / f"{self.count:06d}"
        self.count += 1
        path.write_bytes(data)
        with open(path, "rb") as f:
            kept = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY))
        path.unlink()  # its space goes back when the last use of it does
        return kept

    def tensor(self, value):
        """[value], a plain tensor, on pages"""
        import torch
        if value.numel() * value.element_size() < SMALL:
            return value
        value = value.detach().contiguous()
        raw = value.view(-1).view(torch.uint8).numpy()
        return torch.frombuffer(self.keep(raw), dtype=value.dtype).view(value.shape)


def _entry(source: str, name: str, into: mmap.mmap, files: dict):
    """The bytes of a stored file of a zip, where they are in it; None when it is packed"""
    info = files.get(name)
    if info is None or info.compress_type != 0 or info.file_size < SMALL:
        return None
    names, extra = struct.unpack("<HH", into[info.header_offset + 26:info.header_offset + 30])
    begin = info.header_offset + 30 + names + extra
    return memoryview(into)[begin:begin + info.file_size]


@contextlib.contextmanager
def paged(folder: Path):
    """What torch.export and ExecuTorch do in it holds weights on disk ([Pages] of [folder])"""
    import torch
    import zipfile
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.export.pt2_archive import _package
    from executorch.exir._serialize import _cord, _named_data_store
    pages = Pages(folder)
    reader, store, cord = _package.PT2ArchiveReader, _named_data_store.NamedDataStore, _cord.Cord
    saved = (reader.__init__, reader.read_bytes, store._add_named_data_to_map, cord.append, torch.Tensor.__deepcopy__, torch.nn.Parameter.__deepcopy__)

    def opened(self, source):
        saved[0](self, source)
        self.pages = None
        if isinstance(source, (str, os.PathLike)):
            with zipfile.ZipFile(source) as z, open(source, "rb") as f:
                files = {i.filename.split("/", 1)[-1]: i for i in z.infolist()}
                self.pages = (str(source), mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY), files)

    def read(self, name):
        mapped = None
        if getattr(self, "pages", None) and name.startswith(("data/weights/", "data/constants/")) and not name.endswith(".json"):
            source, into, files = self.pages
            mapped = _entry(source, name, into, files)
        return saved[1](self, name) if mapped is None else mapped

    def add(self, key, data, alignment, local, tensor_layout=None):
        # A weight already kept is a mapped one; anything new goes to a file before the next is made
        if isinstance(data, bytes) and len(data) >= SMALL:
            known = self.data_hash_to_buffer_idx.get(hashlib.sha256(data).digest())
            data = data if known is not None else pages.keep(data)
        return saved[2](self, key, data, alignment, local, tensor_layout)

    def append(self, data):
        if isinstance(data, memoryview):
            self._buffers.append(data)
            self._byte_size += len(data)
        else:
            saved[3](self, data)

    def shared(copy):
        def deepcopy(self, memo):
            plain = type(self) in (torch.Tensor, torch.nn.Parameter) and not isinstance(self.data, FakeTensor) and self.device.type == "cpu"
            if plain and self.numel() * self.element_size() >= SMALL:
                memo[id(self)] = self
                return self
            return copy(self, memo)
        return deepcopy

    reader.__init__, reader.read_bytes, store._add_named_data_to_map, cord.append = opened, read, add, append
    torch.Tensor.__deepcopy__, torch.nn.Parameter.__deepcopy__ = shared(saved[4]), shared(saved[5])
    try:
        yield pages
    finally:
        reader.__init__, reader.read_bytes, store._add_named_data_to_map, cord.append = saved[:4]
        torch.Tensor.__deepcopy__, torch.nn.Parameter.__deepcopy__ = saved[4:]


@contextlib.contextmanager
def sharded(shard: int | None = None):
    """What ExecuTorch writes in it has its weights in .ptd files, "0", "1"…, each up to [shard] bytes ([SHARD]): the backends' own and
    the program's ([outside], for its ExecutorchBackendConfig)"""
    from executorch.exir._serialize._named_data_store import NamedDataStoreOutput
    from executorch.exir.program import _program
    saved, most = _program.serialize_for_executorch, shard or SHARD

    def serialize(emitted, config, serializer, data=None):
        if data is not None:
            sizes, tags, held, at = {}, {}, sum(len(b) for b in emitted.external_constant_buffer), 0
            for entry in data.pte_data.values():
                sizes[entry.buffer_index] = len(data.buffers[entry.buffer_index])
            for index, size in sizes.items():
                if held and held + size > most:
                    held, at = 0, at + 1
                tags[index], held = str(at), held + size
            external = {name: dict(entries) for name, entries in data.external_data.items()}
            for key, entry in data.pte_data.items():
                external.setdefault(tags[entry.buffer_index], {})[key] = entry
            data = NamedDataStoreOutput(buffers=data.buffers, pte_data={}, external_data=external)
        return saved(emitted, config, serializer, data)

    _program.serialize_for_executorch = serialize
    try:
        yield
    finally:
        _program.serialize_for_executorch = saved


def outside(node) -> str | None:
    """The .ptd of a constant the program itself reads (the embeddings): the first; None, the .pte, for a small one"""
    spec = node.meta.get("spec")
    return "0" if spec is not None and spec.nbytes() >= SMALL else None
