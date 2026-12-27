"""Shared .tstt writing for the converters: weight quantizers and the file layout (76-byte header, 128-byte directory
entries, 64-byte aligned blobs). Format details: docs/MODELS.md."""
import struct
import numpy as np


def q8(W):
    """Per-row symmetric int8: (int8 values, f32 scale per row, K)."""
    s = np.abs(W).max(1, keepdims=True) / 127.0
    s[s == 0] = 1.0
    return np.clip(np.round(W / s), -127, 127).astype(np.int8), s.astype(np.float32), W.shape[1]


def pack4(qv):
    """int4 values in [-8, 7], shape (N, K) -> bytes, two per byte (low nibble first)."""
    lo, hi = (qv[:, 0::2] & 0xF).astype(np.uint8), (qv[:, 1::2] & 0xF).astype(np.uint8)
    return (lo | (hi << 4)).astype(np.uint8)


def q4(W, G):
    """Grouped symmetric int4 with a per-group MSE-optimal clipping search: (packed nibbles, f16 scales [N][K/G], G)."""
    N, Kd = W.shape
    assert Kd % G == 0, f"K={Kd} not divisible by G={G}"
    Wg = W.reshape(N, Kd // G, G)
    amax = np.abs(Wg).max(2, keepdims=True)
    amax[amax == 0] = 1e-8
    best_s, best_e = None, None
    for f in np.linspace(0.70, 1.0, 16):
        s = (amax * f / 7.0).astype(np.float16).astype(np.float32)
        e = ((np.clip(np.round(Wg / s), -8, 7) * s - Wg) ** 2).sum(2, keepdims=True)
        if best_e is None:
            best_s, best_e = s, e
        else:
            m = e < best_e
            best_s, best_e = np.where(m, s, best_s), np.where(m, e, best_e)
    qv = np.clip(np.round(Wg / best_s), -8, 7).astype(np.int8).reshape(N, Kd)
    return pack4(qv), best_s.reshape(N, Kd // G).astype(np.float16), G


class Writer:
    """Collects tensors in order, then writes header, directory and blobs. dtype codes: 0 f32, 1 int8, 2 int4, 3 raw
    bytes, 4 f16."""

    def __init__(self):
        self.entries, self.blobs, self.off = [], [], 0

    def blob(self, b):
        self.off = (self.off + 63) & ~63
        start = self.off
        self.blobs.append((start, b))
        self.off += len(b)
        return start

    def raw(self, name, b):
        self.entries.append((name, 3, (len(b),), 0, self.blob(b), len(b), 0, 0))

    def f32(self, name, a):
        b = np.ascontiguousarray(a, dtype="<f4").tobytes()
        self.entries.append((name, 0, a.shape, 0, self.blob(b), len(b), 0, 0))

    def f16(self, name, a):
        h = a.astype("<f2")
        assert np.isfinite(h).all(), f"{name}: f16 overflow"
        self.entries.append((name, 4, a.shape, 0, self.blob(h.tobytes()), h.nbytes, 0, 0))

    def i8(self, name, shape, qv, s, G, rowsums=False):
        s = s.astype("<f4")
        o1 = self.blob(qv.tobytes())
        o2 = self.blob(s.tobytes())
        self.entries.append((name, 1, shape, G, o1, qv.nbytes, o2, s.nbytes))
        if rowsums: self.raw(name + ".ws", qv.astype(np.int32).sum(1).astype("<i4").tobytes())

    def i4(self, name, shape, packed, s, G):
        s = s.astype("<f2")
        o1 = self.blob(packed.tobytes())
        o2 = self.blob(s.tobytes())
        self.entries.append((name, 2, shape, G, o1, packed.nbytes, o2, s.nbytes))

    def write(self, path, version, hp):
        """hp: 16 header hyper-parameters. Returns the file size."""
        hdr = struct.pack("<4sII16I", b"TSTT", version, len(self.entries), *hp)
        base = (len(hdr) + 128 * len(self.entries) + 63) & ~63
        with open(path, "wb") as f:
            f.write(hdr)
            for name, dt, shape, G, o1, n1, o2, n2 in self.entries:
                sh = list(shape) + [1] * (4 - len(shape))
                f.write(struct.pack("<64sII4IIIQQQQ", name.encode(), dt, len(shape), *sh, G, 0,
                                    base + o1, n1, (base + o2) if n2 else 0, n2))
            for start, b in self.blobs:
                f.write(b"\0" * (base + start - f.tell()))
                f.write(b)
        return base + self.off
