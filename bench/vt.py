"""Read/write vanilla-core's .vt named-tensor files (no dependencies beyond the stdlib + torch/numpy-like objects)."""
import struct

def write_vt(path, tensors):
    """tensors: dict name -> torch.Tensor (any float/int dtype, converted to float32)."""
    with open(path, "wb") as f:
        f.write(b"VTNS" + struct.pack("<II", 1, len(tensors)))
        for name, t in tensors.items():
            t = t.detach().to("cpu").float().contiguous()
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)) + nb + struct.pack("<I", t.dim()))
            for d in t.shape:
                f.write(struct.pack("<Q", d))
            f.write(t.numpy().astype("<f4").tobytes())

def read_vt(path):
    import torch
    out = {}
    with open(path, "rb") as f:
        b = f.read()
    assert b[:4] == b"VTNS"
    _, n = struct.unpack_from("<II", b, 4)
    p = 12
    for _ in range(n):
        (nl,) = struct.unpack_from("<I", b, p); p += 4
        name = b[p:p + nl].decode(); p += nl
        (nd,) = struct.unpack_from("<I", b, p); p += 4
        dims = struct.unpack_from("<" + "Q" * nd, b, p); p += 8 * nd
        cnt = 1
        for d in dims:
            cnt *= d
        out[name] = torch.frombuffer(bytearray(b[p:p + 4 * cnt]), dtype=torch.float32).reshape(dims)
        p += 4 * cnt
    return out
