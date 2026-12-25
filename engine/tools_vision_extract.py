"""Extract the Qwen3.5 vision tower from a ComfyUI INT8 safetensors file."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from safetensors import TensorSpec, safe_open, serialize_file

from aigc_engine import paths

PREFIX = "model.visual."
DEFAULT_OUTPUT = paths.MODELS / "q8-vision/model.safetensors"


@lru_cache(maxsize=None)
def regular_hadamard(size):
    h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=np.float32)
    result = h4
    while len(result) < size:
        result = np.kron(result, h4)
    if len(result) != size:
        raise ValueError(f"Invalid ConvRot group size {size}.")
    return result / size**0.5


def to_bfloat16(array):
    # Round to nearest even before dropping the low 16 bits of float32.
    bits = np.asarray(array, dtype="<f4").view("<u4")
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def extract_vision(source: Path, destination: Path = DEFAULT_OUTPUT):
    tensors = {}
    arrays = []
    # Safetensors validates the whole header without reading the language model.
    with safe_open(source, framework="np") as file, source.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(header_size))
        keys = [key for key in file.keys() if key.startswith(PREFIX)]
        if not keys:
            raise ValueError("No model.visual tensors found.")

        def read_float(key):
            if header[key]["dtype"] != "BF16":
                return file.get_tensor(key).astype(np.float32)
            return (read_bfloat16(key).astype("<u4") << 16).view("<f4")

        def read_bfloat16(key):
            entry = header[key]
            start, end = entry["data_offsets"]
            stream.seek(8 + header_size + start)
            return np.frombuffer(stream.read(end - start), dtype="<u2").reshape(entry["shape"])

        for key in keys:
            if key.endswith((".weight_scale", ".comfy_quant")):
                continue
            name = key.removeprefix(PREFIX)
            dtype = header[key]["dtype"]
            if dtype == "I8":
                stem = key.removesuffix(".weight")
                spec = json.loads(file.get_tensor(stem + ".comfy_quant").tobytes())
                if spec["format"] != "int8_tensorwise":
                    raise ValueError(f"Unsupported quantization for {name}.")
                weights = read_float(key) * read_float(stem + ".weight_scale")
                if spec.get("convrot"):
                    group = int(spec.get("convrot_groupsize", 256))
                    if group < 4 or group > weights.shape[-1] or weights.shape[-1] % group:
                        raise ValueError(f"Invalid ConvRot group size for {name}.")
                    weights = (weights.reshape(-1, group) @ regular_hadamard(group)).reshape(weights.shape)
                array = to_bfloat16(weights)
                del weights
            elif dtype == "BF16":
                array = read_bfloat16(key)
            elif dtype in ("F16", "F32"):
                array = to_bfloat16(read_float(key))
            else:
                raise ValueError(f"Unsupported dtype {dtype} for {name}.")
            if name == "patch_embed.proj.weight":
                array = array.transpose(0, 2, 3, 4, 1)
            array = np.ascontiguousarray(array)
            arrays.append(array)  # Keep the backing memory alive through serialize_file.
            tensors[name] = TensorSpec(dtype="bfloat16", shape=array.shape, data_ptr=array.ctypes.data,
                                       data_len=array.nbytes)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        # Write on the same volume and replace atomically so a failed run leaves the last file usable.
        serialize_file(tensors, path)
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    extract_vision(args.source, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
