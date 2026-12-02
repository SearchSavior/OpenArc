"""Read individual tensors (or leading slices of them) from a safetensors file on the Hugging Face Hub with HTTP range
requests, without downloading the file.

    from remote_safetensors import RemoteSafetensors
    f = RemoteSafetensors("thinkingmachines/Inkling-2-Mini", "model-00001-of-00001.safetensors")
    amax = f.get("model.llm.layers.0.mlp.experts.w13_weight_amax")
    first_experts = f.get("model.llm.layers.0.mlp.experts.w13_weight", rows=4)  # experts 0..3 only
"""

import json
import os
import struct
import urllib.request

import numpy as np
import torch

_DTYPES = {
    "F32": (torch.float32, 4),
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "U8": (torch.uint8, 1),
    "I64": (torch.int64, 8),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
}


class RemoteSafetensors:
    def __init__(self, repo: str, filename: str, revision: str = "main"):
        self.url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        header_len = struct.unpack("<Q", self._range(0, 8))[0]
        self.header = json.loads(self._range(8, header_len))
        self.metadata = self.header.pop("__metadata__", None)
        self.data_start = 8 + header_len

    def _range(self, start: int, length: int) -> bytes:
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{start + length - 1}"})
        token = os.environ.get("HF_TOKEN")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(request) as response:
            data = response.read()
        if len(data) != length:
            raise IOError(f"short read: {len(data)} of {length} bytes")
        return data

    def keys(self):
        return self.header.keys()

    def get(self, name: str, rows: int | None = None) -> torch.Tensor:
        """The tensor `name`, or only its first `rows` entries along dim 0."""
        info = self.header[name]
        dtype, itemsize = _DTYPES[info["dtype"]]
        shape = list(info["shape"])
        begin, end = info["data_offsets"]
        if rows is not None:
            row_bytes = (end - begin) // shape[0]
            shape[0] = min(rows, shape[0])
            end = begin + row_bytes * shape[0]
        raw = self._range(self.data_start + begin, end - begin)
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dtype).reshape(shape).clone()


if __name__ == "__main__":
    f = RemoteSafetensors("thinkingmachines/Inkling-2-Mini", "model-00001-of-00001.safetensors")
    for layer in (0, 10, 19):
        for w in ("w13", "w2"):
            prefix = f"model.llm.layers.{layer}.mlp.experts.{w}_weight"
            amax = f.get(prefix + "_amax")
            den = f.get(prefix + "_outer_scale_denominator")
            print(f"layer {layer:2d} {w:3s} amax min/max {amax.min():.4g}/{amax.max():.4g}  denominator {den.item()}")
    scale = f.get("model.llm.layers.0.mlp.experts.w13_weight_scale", rows=1).float()
    print("NVFP4 block scales (expert 0): min/max/mean", scale.min().item(), scale.max().item(), scale.mean().item())
    mx = f.get("model.llm.layers.20.mlp.experts.w13_weight_scale", rows=1).numpy().astype(np.int32) - 127
    print("MXFP8 exponents (expert 0): min/max", mx.min(), mx.max())
