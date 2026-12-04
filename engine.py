"""CPU version of foidfinder's Haruka engine, using foidfinder's own compressed weights.

Follows packages/engine/src/models/haruka in AlpinDale/foidfinder (Apache-2.0),
rewritten from the WebGPU shaders into NumPy.
"""
import gzip
import json
import os

import numpy as np
from PIL import Image

F32 = np.float32
EPS = 1e-6


def read_safetensors(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for name, t in header.items():
        if name != "__metadata__":
            a, b = t["data_offsets"]
            out[name] = (t["dtype"], t["shape"], data[a:b])
    return out


def dequantize(tensors, name, spec, chunk=2048):
    """Byte planes -> zigzag integer codes -> times one step size per row."""
    rows, cols = spec["shape"]
    planes = [
        np.frombuffer(gzip.decompress(tensors[f"{name}.plane{i}"][2].tobytes()), dtype=np.uint8)
        for i in range(spec["planes"])
    ]
    step = tensors[f"{name}.step"][2].tobytes()
    step = np.frombuffer(step, dtype="<f2").astype(F32)
    out = np.empty((rows, cols), dtype=F32)
    for r0 in range(0, rows, chunk):  # in pieces, to keep peak memory low
        r1 = min(rows, r0 + chunk)
        z = np.zeros((r1 - r0) * cols, dtype=np.int32)
        for i, p in enumerate(planes):
            z |= p[r0 * cols:r1 * cols].astype(np.int32) << (8 * i)
        code = (z >> 1) ^ -(z & 1)
        out[r0:r1] = code.reshape(r1 - r0, cols).astype(F32) * step[r0:r1, None]
    return out


def layer_norm(x, w, b):
    x = x - x.mean(-1, keepdims=True)
    x /= np.sqrt(np.mean(x * x, -1, keepdims=True) + F32(EPS))
    x *= w
    x += b
    return x


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def softmax(x, axis):
    x = x - x.max(axis, keepdims=True)
    np.exp(x, out=x)
    x /= x.sum(axis, keepdims=True)
    return x


class Haruka:
    def __init__(self, folder):
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        if cfg["quantization"]["format"] != "foidfinder-haruka-rowstep1":
            raise ValueError("Unknown model format")
        self.m = m = cfg["model"]
        self.tags, self.categories = cfg["tags"], cfg["categories"]
        self.thresholds = cfg["thresholds"]

        tensors = read_safetensors(os.path.join(folder, "model.safetensors"))
        compressed = cfg["quantization"]["layers"]
        self.w = {name: dequantize(tensors, name, spec) for name, spec in compressed.items()}
        # Everything else is stored as 16-bit floats.
        for name, (dtype, shape, raw) in tensors.items():
            if dtype == "F16" and name not in self.w and not name.endswith(".step"):
                self.w[name] = np.frombuffer(raw.tobytes(), dtype="<f2").astype(F32).reshape(shape)
        self.cos, self.sin = self._rope()

    def _rope(self):
        """2D rotary position table; the first (CLS) token is not rotated."""
        m = self.m
        grid = m["img_size"] // m["patch_size"]
        half = m["dim"] // m["heads"] // 2
        nb = half // 2
        n = np.arange(grid * grid)
        gy, gx = (n // grid).astype(F32), (n % grid).astype(F32)
        ang = np.zeros((grid * grid + 1, half), dtype=F32)
        for b in range(half):
            band = F32(1 / F32(10000.0 ** float(F32((b % nb) / nb))))
            pos = (gy if b < nb else gx) / F32(grid) * F32(m["rope_ref_grid"])
            ang[1:, b] = pos * band
        return np.cos(ang), np.sin(ang)

    def _linear(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def _norm(self, x, name):
        return layer_norm(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def patches(self, img):
        """White background, letterboxed bicubic resize, raw 0-255 values cut into patches."""
        size, p = self.m["img_size"], self.m["patch_size"]
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        img = bg.convert("RGB")
        w, h = img.size
        r = min(size / w, size / h)
        nw, nh = max(1, int(w * r)), max(1, int(h * r))
        canvas = Image.new("RGB", (size, size), (255, 255, 255))
        canvas.paste(img.resize((nw, nh), Image.Resampling.BICUBIC), ((size - nw) // 2, (size - nh) // 2))
        a = np.asarray(canvas, dtype=F32)
        g = size // p
        return a.reshape(g, p, g, p, 3).transpose(0, 2, 1, 3, 4).reshape(g * g, p * p * 3)

    def _block(self, x, i):
        D, H = self.m["dim"], self.m["heads"]
        N, hd = x.shape[0], D // H
        b = f"blocks.{i}."
        qkv = self._linear(self._norm(x, b + "norm1"), b + "qkv")
        q, k, v = (qkv[:, j * D:(j + 1) * D].reshape(N, H, hd).transpose(1, 0, 2) for j in range(3))
        for t in (q, k):
            a, c = t[..., 0::2].copy(), t[..., 1::2].copy()
            t[..., 0::2] = a * self.cos - c * self.sin
            t[..., 1::2] = c * self.cos + a * self.sin
        # One head at a time keeps memory small. The attention scale is folded into the weights.
        att = np.empty((N, D), dtype=F32)
        for h in range(H):
            att[:, h * hd:(h + 1) * hd] = softmax(q[h] @ k[h].T, -1) @ v[h]
        x += self._linear(att, b + "proj")
        gate, val = np.split(self._linear(self._norm(x, b + "norm2"), b + "fc1"), 2, axis=1)
        hidden = self._norm(gate * sigmoid(gate) * val, b + "mlp_norm")
        x += self._linear(hidden, b + "fc2")
        return x

    def _slots(self, k, v, queries, bias):
        """Attention pooling: patches compete between queries, then are gated by a sigmoid."""
        Hp = self.m["pool_heads"]
        N, D = k.shape
        hd = D // Hp
        Q = queries.shape[0]
        z = np.empty((Q, D), dtype=F32)
        mass = np.zeros(Q, dtype=F32)
        for h in range(Hp):
            s = slice(h * hd, (h + 1) * hd)
            logits = k[:, s] @ queries[:, s].T  # [N, Q]
            gate = sigmoid(logits + bias)
            att = softmax(logits, -1) * gate
            z[:, s] = att.T @ v[:, s]
            mass += att.sum(0)
        return z, mass / Hp

    def __call__(self, img):
        """Probability for every tag."""
        m, w = self.m, self.w
        D, C, Q, E = m["dim"], m["coarse_queries"], m["leaf_queries"], m["leaf_dim"]
        patches = self.patches(img) @ w["patch_w"].T + w["patch_b"].reshape(-1, D)
        x = np.concatenate([w["cls"].reshape(1, D), patches]).astype(F32)
        for i in range(m["depth"]):
            x = self._block(x, i)
        x = self._norm(self._norm(x, "norm"), "pool.norm")
        kv = self._linear(x, "pool.kv")
        k, v = kv[:, :D], kv[:, D:]

        z1, _ = self._slots(k, v, w["pool.q_coarse"].reshape(C, D), w["pool.q_coarse_bias"].reshape(C))
        parent = np.repeat(self._norm(z1, "pool.trunk_norm"), Q // C, axis=0)
        q_leaf = self._norm(parent + w["pool.q_child"].reshape(Q, D), "pool.child_q_norm")
        z2, mass = self._slots(k, v, q_leaf, w["pool.q_child_bias"].reshape(Q))

        tree = self._norm(parent + z2, "pool.leaf_norm") * (mass / (mass + 4))[:, None]
        leaf = np.einsum("qd,qde->qe", tree, w["pool.leaf.weight"].reshape(Q, D, E)) + w["pool.leaf.bias"].reshape(Q, E)
        return sigmoid(w["head.weight"] @ leaf.reshape(-1).astype(F32) + w["head.bias"].reshape(-1))
