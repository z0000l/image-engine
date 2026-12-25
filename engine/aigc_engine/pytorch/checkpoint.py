"""Reading safetensors files, MLX's 8-bit ones among them, a tensor or a few rows at a time.

The files are read, not mapped: on Windows PyTorch maps a file copy-on-write, which charges the page file for all of it
("The paging file is too small"), and reading straight through is faster from a cold disk. What was read lately comes
from the system's file cache."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

# U32: MLX packs four 8-bit codes into each number, the first in the lowest byte, so its bytes are the codes in order.
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
          "U32": torch.uint8, "U8": torch.uint8, "I8": torch.int8, "I32": torch.int32, "I64": torch.int64,
          "BOOL": torch.bool}
HEADER_LIMIT = 100_000_000


class BadCheckpoint(ValueError):
    """A file that is not what the model needs: broken, or of another model."""


class Entry:
    """One tensor of a file. `shape` is in the numbers of `dtype` (four times as many columns for packed codes)."""

    __slots__ = ("path", "dtype", "shape", "start", "bytes", "packed")

    def __init__(self, path, described, base):
        if described["dtype"] not in DTYPES:
            raise BadCheckpoint(f"{path.name}: unsupported type {described['dtype']}.")
        start, end = described["data_offsets"]
        shape = tuple(described["shape"])
        self.path, self.dtype, self.start, self.bytes = path, DTYPES[described["dtype"]], base + start, end - start
        self.packed = described["dtype"] == "U32"
        self.shape = (*shape[:-1], shape[-1] * 4) if self.packed else shape
        if math.prod(self.shape) * self.dtype.itemsize != self.bytes:
            raise BadCheckpoint(f"{path.name}: a tensor's size does not match its shape.")


def _header(path):
    with path.open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        if not 2 <= size <= min(HEADER_LIMIT, path.stat().st_size - 8):
            raise BadCheckpoint(f"{path.name} is not a safetensors file.")
        try:
            header = json.loads(file.read(size))
        except ValueError as error:
            raise BadCheckpoint(f"{path.name} is not a safetensors file.") from error
    metadata = header.pop("__metadata__", None) or {}
    return metadata, {name: Entry(path, described, 8 + size) for name, described in header.items()}


class Shards:
    """The tensors of one file, or of all safetensors files of a folder."""

    def __init__(self, path):
        path = Path(path)
        files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
        files = [file for file in files if not file.name.startswith(".")]
        if not files or not files[0].is_file():
            raise FileNotFoundError(path)
        self.path, self.metadata, self.entries = path, {}, {}
        for file in files:
            metadata, entries = _header(file)
            self.metadata.update(metadata)
            self.entries.update(entries)

    def __contains__(self, name):
        return name in self.entries

    def read_into(self, name, target, start=0):
        """The bytes of `name` from `start` on into `target`, a writable one-dimensional uint8 array, until it is
        full."""
        entry = self.entries[name]
        if start + len(target) > entry.bytes:
            raise BadCheckpoint(f"{entry.path.name}: {name} is smaller than what is read of it.")
        with entry.path.open("rb", buffering=0) as file:
            file.seek(entry.start + start)
            view, done = memoryview(target), 0
            while done < len(target):
                count = file.readinto(view[done:done + (1 << 30)])
                if not count:
                    raise BadCheckpoint(f"{entry.path.name} ends too early.")
                done += count

    def read(self, name):
        entry = self.entries[name]
        raw = torch.empty(entry.bytes, dtype=torch.uint8)
        if entry.bytes:
            self.read_into(name, raw.numpy())
        return raw.view(entry.dtype).reshape(entry.shape)

    def rows(self, name, indices):
        """Rows of a matrix without reading the rest of it."""
        entry = self.entries[name]
        width = entry.bytes // entry.shape[0]
        raw = np.empty((len(indices), width), np.uint8)
        with entry.path.open("rb", buffering=0) as file:
            for place, index in enumerate(indices):
                if not 0 <= index < entry.shape[0]:
                    raise IndexError(f"Row {index} of {name}, which has {entry.shape[0]}.")
                file.seek(entry.start + int(index) * width)
                if file.readinto(memoryview(raw[place])) != width:
                    raise BadCheckpoint(f"{entry.path.name} ends too early.")
        return torch.from_numpy(raw).view(entry.dtype).reshape(len(indices), *entry.shape[1:])
