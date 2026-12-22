#!/usr/bin/env python3
"""Convert INT2 (2-bit packed) weight tensors in a TFLite model to INT8
(zero-extended 0..3), preserving the existing per-tensor/per-channel
quantization parameters.  The MediaTek AOT plugin does not support INT2.

The LiteRT model wrapper refuses to resize a tensor in place, so each INT2
tensor is replaced by a new INT8 tensor (same shape/quantization/weights)
and every use is redirected to it.
"""
import sys
import numpy as np
import ai_edge_litert.litert_model.litert_model as lm


def unpack_int2(packed: np.ndarray, shape) -> np.ndarray:
    # 4 values per byte, least-significant 2 bits first
    u = packed.reshape(-1, 4)
    vals = np.stack([u & 3, (u >> 2) & 3, (u >> 4) & 3, (u >> 6) & 3], axis=1)
    return vals.reshape(-1).astype(np.int8).reshape(shape)


def convert_subgraph(sg) -> int:
    count = 0
    # snapshot: adding/removing tensors changes the list
    targets = [t for t in sg.tensors
               if t.element_type == lm.ElementType.INT2 and t.weights_bytes]
    for t in targets:
        packed = np.frombuffer(t.weights_bytes, dtype=np.uint8)
        vals = unpack_int2(packed, t.shape)
        name = (t.name or f"int2_{t.index}") + "_int8"
        new = sg.add_tensor(
            shape=list(t.shape),
            element_type=lm.ElementType.INT8,
            name=name,
            quantization=t.quantization,
            weights=vals,
        )
        sg.replace_all_uses(t, new)
        sg.remove_tensor(t)
        count += 1
    return count


def main(src: str, dst: str) -> None:
    m = lm.Model.load_from_file(src)
    total = 0
    for si in range(len(m.subgraphs)):
        total += convert_subgraph(m.subgraph(si))
    print(f"converted {total} INT2 tensors to INT8", flush=True)
    data = m.serialize()
    with open(dst, "wb") as f:
        f.write(data)
    print("serialized", dst, len(data), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])