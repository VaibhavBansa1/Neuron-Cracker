"""Neuron Cracker engine: runs a GGUF with every internal value open to reading and changing.

The model file is opened read-only. Bit flips live in a small overlay in memory; the file never changes.
"""
import hashlib
import math
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import gguf
import numpy as np
import torch
import torch.nn.functional as F

from arch import ARCHS, why_not_runnable
from tok import Tok

ACTS = {
    "silu": F.silu, "relu": F.relu, "gelu": lambda x: F.gelu(x, approximate="tanh"), "tanh": torch.tanh, "sigmoid": torch.sigmoid,
    "identity": lambda x: x, "zero": torch.zeros_like,
}
LAZY = "per_layer_token_embd.weight"  # Gemma 4's second word table: huge, so rows are read from disk when needed
DEV = "cuda" if torch.cuda.is_available() else "cpu"
GRID = 12288  # most neurons per layer sent to the 3D view


OPENED = {}  # the file inspect() has just read, so Engine does not read the same lists again


# ---------- unpacking on the graphics card ----------
# The same sums as gguf.quants, which does them on the processor and is far slower. b: one row of bytes per block.
def _f16(b):
    return b.contiguous().view(torch.float16).float()


def _q8_0(b):
    return b[:, 2:].contiguous().view(torch.int8).float() * _f16(b[:, :2])


def _q4_k(b):
    n = len(b)
    a, m, x = b[:, 4:16].view(n, 3, 4).unbind(1)
    scale = torch.cat([a & 63, (x & 15) | ((a >> 2) & 48)], 1).float() * _f16(b[:, :2])
    least = torch.cat([m & 63, (x >> 4) | ((m >> 2) & 48)], 1).float() * _f16(b[:, 2:4])
    q = b[:, 16:].view(n, 4, 1, 32)
    return scale[..., None] * torch.cat([q & 15, q >> 4], 2).view(n, 8, 32).float() - least[..., None]


def _q6_k(b):
    n = len(b)
    ql, qh = b[:, :128].view(n, 2, 1, 64), b[:, 128:192].view(n, 2, 1, 32)
    low = torch.cat([ql & 15, ql >> 4], 2).view(n, 8, 32)
    high = torch.cat([(qh >> k) & 3 for k in (0, 2, 4, 6)], 2).view(n, 8, 32)
    scale = _f16(b[:, 208:]) * b[:, 192:208].contiguous().view(torch.int8).float()
    return scale[..., None] * ((low | (high << 4)).to(torch.int8) - 32).view(n, 16, 16).float()


FAST = {"Q8_0": _q8_0, "Q4_K": _q4_k, "Q6_K": _q6_k}


def read_meta(reader):
    out = {}
    for k, f in reader.fields.items():
        if not k.startswith("GGUF."):
            try:
                out[k] = f.contents()
            except Exception:
                out[k] = "(unreadable)"
    return out


class Weights:
    """Tensor bytes from the file, plus an overlay of flipped bits."""

    def __init__(self, path):
        self.path = path
        self.reader = gguf.GGUFReader(path, "r")
        self.meta = read_meta(self.reader)
        self.t = {t.name: t for t in self.reader.tensors}

    def geom(self, name):
        """(numbers per block, bytes per block, number of blocks)"""
        t = self.t[name]
        n, b = gguf.GGML_QUANT_SIZES[t.tensor_type]
        return n, b, t.n_bytes // b

    def raw(self, name):
        return self.t[name].data.reshape(-1).view(np.uint8)

    def decode(self, name, raw):
        with np.errstate(all="ignore"):
            return np.asarray(gguf.quants.dequantize(raw, self.t[name].tensor_type), dtype=np.float32)

    def load(self, name):
        t = self.t[name]
        shape = tuple(int(x) for x in reversed(t.shape))
        d = t.data
        a = d.astype(np.float32) if d.dtype.kind == "f" else self.decode(name, d)
        return torch.from_numpy(np.array(a, dtype=np.float32).reshape(shape))

    def load_fast(self, name):
        """The 16-bit weights of one table, unpacked on the graphics card a piece at a time. None if it has to go the usual way."""
        t = self.t[name]
        go = FAST.get(t.tensor_type.name)
        if DEV != "cuda" or not go or len(t.shape) != 2:
            return None
        n, b, blocks = self.geom(name)
        out, raw, step = torch.empty(blocks * n, dtype=torch.half, device=DEV), self.raw(name), (1 << 24) // b
        for i in range(0, blocks, step):
            out[i * n:(i + step) * n] = go(torch.from_numpy(np.array(raw[i * b:(i + step) * b])).to(DEV).view(-1, b)).reshape(-1)
        return out.view(*(int(x) for x in reversed(t.shape)))

    def rows(self, name, ids, flips):
        """Decode some rows of a table straight from the file, with flips applied."""
        t = self.t[name]
        width = t.n_bytes // int(t.shape[1])
        by = np.stack([np.array(self.raw(name)[i * width:(i + 1) * width], dtype=np.uint8) for i in ids])
        b = self.geom(name)[1]
        for f in flips:
            row, at = divmod(f["block"] * b + f["byte"], width)
            for n, i in enumerate(ids):
                if i == row:
                    by[n, at] ^= 1 << f["bit"]
        if t.data.dtype.kind == "f":
            return torch.from_numpy(np.frombuffer(by.tobytes(), t.data.dtype).astype(np.float32).reshape(len(ids), -1))
        return torch.from_numpy(self.decode(name, by).copy())

    def block_values(self, name, block, flips):
        """Decode one block with the given (byte, bit) flips applied."""
        n, b, _ = self.geom(name)
        by = np.array(self.raw(name)[block * b:(block + 1) * b], dtype=np.uint8)
        for byte, bit in flips:
            by[byte] ^= 1 << bit
        if self.t[name].data.dtype.kind == "f":
            return np.frombuffer(by.tobytes(), self.t[name].data.dtype).astype(np.float32)
        return self.decode(name, by.reshape(1, b)).reshape(-1)


def describe_bit(ttype, byte, bit):
    """Say what a bit means, for the formats where that is simple."""
    n = ttype.name
    if n == "Q8_0":
        if byte < 2:
            k = byte * 8 + bit
            part = "sign" if k == 15 else f"exponent bit {k-10}" if k >= 10 else f"fraction bit {k}"
            return f"block scale, {part} (changes 32 weights)"
        return f"weight {byte-2} in block, " + ("sign bit" if bit == 7 else f"bit {bit}")
    if n in ("F16", "BF16", "F32"):
        k = byte * 8 + bit
        top, frac = (31, 23) if n == "F32" else (15, 10 if n == "F16" else 7)
        return "one weight, " + ("sign bit" if k == top else f"exponent bit {k-frac}" if k >= frac else f"fraction bit {k}")
    return f"byte {byte}, bit {bit} of the block"


def inspect(path):
    w = Weights(path)
    m = w.meta
    arch = m.get("general.architecture", "?")
    groups, types = {}, {}
    for t in w.reader.tensors:
        g = re.match(r"blk\.(\d+)\.", t.name)
        key = int(g[1]) if g else -1
        groups.setdefault(key, []).append(dict(name=t.name, shape=[int(x) for x in t.shape],
                                               type=t.tensor_type.name, bytes=int(t.n_bytes)))
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + int(t.n_elements)
    small = {k: v for k, v in m.items() if not isinstance(v, list) and len(str(v)) < 200}
    why = why_not_runnable(arch, m, w.t)
    if not why:
        try:
            Tok(m)
        except ValueError as e:
            why = str(e)
    OPENED.clear()
    if not why:
        OPENED[path] = w
    return dict(path=path, file=os.path.basename(path), bytes=os.path.getsize(path), arch=arch,
                name=m.get("general.name", ""), meta=small, layers=[dict(id=k, tensors=groups[k]) for k in sorted(groups)],
                params=sum(int(t.n_elements) for t in w.reader.tensors), types=types, why=why)


class Engine:
    def __init__(self, path):
        self.lock = threading.RLock()
        self.stop = False
        self.w = w = OPENED.pop(path, None) or Weights(path)
        self.path, m = path, w.meta
        self.arch = a = m["general.architecture"]
        why = why_not_runnable(a, m, w.t)
        if why:
            raise ValueError(why)
        self.spec = ARCHS[a]
        self.tok = Tok(m)
        g = lambda k, d=None: m.get(f"{a}.{k}", d)
        self.L, self.D, self.H = g("block_count"), g("embedding_length"), g("attention.head_count")
        self.KV, ff = g("attention.head_count_kv", self.H), g("feed_forward_length")
        if isinstance(self.H, list) or isinstance(self.KV, list):
            raise ValueError("this model changes its number of attention heads between layers")
        self.ffs = ff if isinstance(ff, list) else [ff] * self.L
        self.FF = max(self.ffs)
        self.hd = g("attention.key_length") or self.D // self.H
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.max = min(g("context_length", 2048), 2048)
        # Kept as 16-bit and widened to 32-bit when used, so larger models fit. A tensor whose values would not
        # survive that (a flipped bit can make them huge) is kept as 32-bit.
        with ThreadPoolExecutor(8) as ex:
            sha = ex.submit(self._sha)
            names = [n for n in w.t if n != LAZY]
            fast = {n: x for n in names if (x := w.load_fast(n)) is not None}
            slow = [n for n in names if n not in fast]
            fast.update(zip(slow, ex.map(lambda n: self._store(w.load(n)), slow)))
            self.p = {n: fast[n] for n in names}
            self.sha = sha.result()
        self.tied = "output.weight" not in self.p
        inv_of = lambda base, hd: 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
        inv = inv_of(g("rope.freq_base", 10000.0), self.hd) / g("rope.scaling.factor", 1.0)
        if "rope_freqs.weight" in self.p:
            inv = inv / self.p["rope_freqs.weight"].double().cpu()
        self.rot = [self._angles(inv)]
        every, self.window = self.spec.get("local_every"), g("attention.sliding_window")
        self.local = [bool(every) and i % every != every - 1 for i in range(self.L)]
        small = g("attention.key_length_swa", self.hd)
        if g("attention.sliding_window_pattern"):
            self.local = [bool(x) for x in g("attention.sliding_window_pattern")]
        if any(self.local):
            self.rot.append(self._angles(inv_of(g("rope.freq_base_swa", self.spec.get("local_base", 10000.0)), small)))
        self.hds = [small if x else self.hd for x in self.local]
        # layers that own their keys and values; later ones read those of the last owner of the same kind
        own = self.L - g("attention.shared_kv_layers", 0)
        self.src = [i if i < own else own - (2 if self.local[i] else 1) for i in range(self.L)]
        self.scale = self.spec.get("attn_scale")
        self.cap = g("final_logit_softcapping", 0)
        self.ple = g("embedding_length_per_layer_input", 0)
        self.k, self.v = self._cache(self.max)
        self.masks_key, self.masks = None, None
        self.flips = []
        self.dirs, self.gaps, self.qbits = {}, {}, None
        self.reset()

    @staticmethod
    def _store(t):
        t = t.to(DEV)
        return t.half() if t.dim() == 2 else t

    def P(self, name):
        return self.p[name].float()

    def _sha(self):
        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            while b := f.read(1 << 24):
                h.update(b)
        return h.hexdigest()

    def _angles(self, inv):
        a = torch.outer(torch.arange(self.max, dtype=torch.float64), inv)
        return a.cos().float().to(DEV), a.sin().float().to(DEV)

    def _cache(self, n):
        new = lambda: [torch.zeros(self.KV, n, h, device=DEV) if self.src[i] == i else None for i, h in enumerate(self.hds)]
        return new(), new()

    def reset(self):
        self.ids, self.trace, self.last, self.sig, self.first = [], [], None, None, 0

    # ---------- edits ----------
    def set_flips(self, flips):
        """Make the live weights equal file + exactly these flips."""
        flips = [dict(tensor=f["tensor"], block=int(f["block"]), byte=int(f["byte"]), bit=int(f["bit"])) for f in flips]
        for f in flips:
            if f["tensor"] not in self.w.t:
                raise ValueError(f"No tensor named {f['tensor']}")
            _, b, nb = self.w.geom(f["tensor"])
            if not (0 <= f["block"] < nb and 0 <= f["byte"] < b and 0 <= f["bit"] < 8):
                raise ValueError(f"Bit is outside {f['tensor']}: {nb} blocks of {b} bytes")
        by = {}
        for f in flips:
            by.setdefault((f["tensor"], f["block"]), []).append((f["byte"], f["bit"]))
        for key in {(f["tensor"], f["block"]) for f in self.flips} | set(by):
            if key[0] == LAZY:
                continue  # applied when its rows are read
            n, _, _ = self.w.geom(key[0])
            val = torch.from_numpy(self.w.block_values(*key, by.get(key, [])).copy()).to(DEV)
            if self.p[key[0]].dtype == torch.half and float(val.abs().nan_to_num(9e9).max()) > 60000:
                self.p[key[0]] = self.p[key[0]].float()
            self.p[key[0]].view(-1)[key[1] * n:(key[1] + 1) * n] = val.to(self.p[key[0]].dtype)
        for name in {f["tensor"] for f in self.flips} - {f["tensor"] for f in flips} - {LAZY}:
            if self.p[name].dim() == 2 and self.p[name].dtype != torch.half:
                self.p[name] = self.p[name].half()
        self.flips = flips

    def flip_info(self, f):
        n, b, _ = self.w.geom(f["tensor"])
        old = self.w.block_values(f["tensor"], f["block"], [])
        new = self.w.block_values(f["tensor"], f["block"], [(f["byte"], f["bit"])])
        i = int(np.argmax(np.nan_to_num(np.abs(new - old), nan=np.inf)))
        fl = lambda x: float(x) if np.isfinite(x) else str(x)
        return dict(**f, what=describe_bit(self.w.t[f["tensor"]].tensor_type, f["byte"], f["bit"]),
                    old=fl(old[i]), new=fl(new[i]), changed=int((old != new).sum()),
                    offset=int(self.w.t[f["tensor"]].data_offset) + f["block"] * b + f["byte"])

    def random_flip(self, rng, tensor=None, where="any"):
        names = [tensor] if tensor else [n for n in self.w.t if n.endswith(".weight") and "rope" not in n]
        size = np.array([self.w.t[n].n_bytes for n in names], dtype=np.float64)
        name = names[int(rng.choice(len(names), p=size / size.sum()))]
        _, b, nb = self.w.geom(name)
        byte, bit = int(rng.integers(b)), int(rng.integers(8))
        if where == "scale" and self.w.t[name].tensor_type.name == "Q8_0":
            byte, bit = 1, int(rng.integers(2, 7))  # exponent bits of the block scale
        return dict(tensor=name, block=int(rng.integers(nb)), byte=byte, bit=bit)

    def _act(self, il, x, e):
        base = ACTS[self.spec["act"]](x)
        s = e.get("act") or {}
        if not s or s["fn"] == self.spec["act"] or s["percent"] <= 0:
            return base
        key = (s["percent"], s["scope"], s["seed"])
        if key != self.masks_key:
            g = torch.Generator().manual_seed(int(s["seed"]))
            if s["scope"] == "layers":
                on = torch.randperm(self.L, generator=g)[:round(self.L * s["percent"] / 100)]
                m = torch.zeros(self.L, 1, dtype=torch.bool)
                m[on] = True
            else:
                m = torch.zeros(self.L, self.FF, dtype=torch.bool)
                n = self.ffs
                for i in range(self.L):
                    m[i, torch.randperm(n[i], generator=g)[:round(n[i] * s["percent"] / 100)]] = True
            self.masks, self.masks_key = m.to(DEV), key
        return torch.where(self.masks[il][..., :x.shape[-1]], ACTS[s["fn"]](x), base)

    def direction(self, s):
        """Unit steering direction, one row per layer."""
        key = self.dir_key(s)
        if key in self.dirs:
            return self.dirs[key]
        if s["kind"] == "random":
            v = torch.randn(self.D, generator=torch.Generator().manual_seed(int(s.get("seed", 0)))).to(DEV)
            v = v.expand(self.L, -1)
        else:
            if not s.get("a", "").strip():
                raise ValueError("Steering needs a word or phrase.")
            flips = self.flips
            self.set_flips([])  # directions always come from the untouched model
            try:
                if s["kind"] == "word":
                    ids = self.tok.encode(" " + s["a"].strip())
                    ids = [i for i in ids if i != self.tok.bos]
                    U = self.P("token_embd.weight" if self.tied else "output.weight")
                    v = (U[ids].mean(0) - U.mean(0)).expand(self.L, -1)
                else:
                    if not s.get("b", "").strip():
                        raise ValueError("Contrast steering needs both phrases.")
                    A, B = self._mean_resid(s["a"]), self._mean_resid(s["b"])
                    v = A - B
                    self.gaps[key] = ((A + B) / 2, v.norm(dim=-1).clamp_min(1e-9), (A.norm(dim=-1) + B.norm(dim=-1)) / 2)
            finally:
                self.set_flips(flips)
        self.dirs[key] = v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        return v

    @staticmethod
    def dir_key(s):
        return s["kind"], s.get("a", ""), s.get("b", ""), s.get("seed", 0)

    def _mean_resid(self, text):
        """Average internal vector per layer over some example lines."""
        lines = [x.strip() for x in text.split("\n") if x.strip()]
        return torch.stack([self._mean_line(x) for x in lines]).mean(0)

    def _mean_line(self, text):
        ids = self.tok.encode(text)
        k, v = self.k, self.v
        self.k, self.v = self._cache(len(ids))
        try:
            r = self._forward(ids, 0, {}, want="resid")
        finally:
            self.k, self.v = k, v
        return r[:, 1:].mean(1) if len(ids) > 1 else r[:, 0]

    # ---------- forward ----------
    def norm(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def rope(self, x, pos, local):
        cos, sin = self.rot[int(local)]
        c, s = cos[pos:pos + x.shape[1]], sin[pos:pos + x.shape[1]]
        if self.spec["rope"] == "half":
            a, b = x.chunk(2, -1)
            return torch.cat([a * c - b * s, a * s + b * c], -1)
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)

    @staticmethod
    def squeeze(w, bits):
        """Store weights with fewer bits: one shared scale for every 32 weights, each weight rounded to a whole number."""
        n = 32 if w.shape[-1] % 32 == 0 else w.shape[-1]
        x = w.reshape(*w.shape[:-1], -1, n)
        if bits == 1:
            return (x.sign() * x.abs().mean(-1, keepdim=True)).reshape(w.shape)
        top = 2 ** (bits - 1) - 1
        s = x.abs().amax(-1, keepdim=True) / top
        return ((x / s.clamp_min(1e-30)).round() * s).reshape(w.shape)

    def lin(self, x, name):
        b = self.p.get(name + ".bias")
        w = self.P(name + ".weight")
        x = x @ (self.squeeze(w, self.qbits) if self.qbits else w).T
        return x if b is None else x + b

    def unembed(self, h):
        h = self.norm(h, self.p["output_norm.weight"])
        lg = h @ self.P("token_embd.weight" if self.tied else "output.weight").T
        return self.cap * torch.tanh(lg / self.cap) if self.cap else lg

    def per_layer(self, ids, h):
        """Gemma 4: a small extra input for every layer, from the second word table and the word itself."""
        t = self.w.rows(LAZY, ids, [f for f in self.flips if f["tensor"] == LAZY]).to(DEV)
        t = t.view(len(ids), self.L, self.ple) * math.sqrt(self.ple)
        q = self.lin(h, "per_layer_model_proj").view(len(ids), self.L, self.ple) / math.sqrt(self.D)
        return (self.norm(q, self.p["per_layer_proj_norm.weight"]) + t) / math.sqrt(2)

    @torch.inference_mode()
    def _forward(self, ids, pos, edits, want="trace", tap=None):
        """Run ids at positions pos.. on top of the cache. "trace" fills the trace; "logits", "last" (the last word only), "resid" and "path" return them.

        tap: a dict naming a layer; it is filled with that layer's inner values and every layer's vectors.
        """
        T, L = len(ids), self.L
        h = self.p["token_embd.weight"][torch.tensor(ids, device=DEV)].float()
        if self.spec.get("scale_embed"):
            h = h * math.sqrt(self.D)
        off = {}
        for l, i in edits.get("off", []):
            off.setdefault(l, []).append(i)
        steer = [(self.direction(s), s) for s in edits.get("steer", []) if s["strength"]] if want != "resid" else []
        self.qbits = edits.get("quant")  # set after the directions, which always use the untouched model
        extra = self.per_layer(ids, h) if self.ple else None
        if tap is not None:
            tap.update(start=h, after=[], mid=[])
        mask = None
        if T > 1:
            mask = torch.full((T, pos + T), float("-inf"), device=DEV).triu(pos + 1)
        near = mask
        if any(self.local) and pos + T > self.window:
            far = torch.arange(pos, pos + T, device=DEV)[:, None] - torch.arange(pos + T, device=DEV) >= self.window
            near = (torch.zeros(T, pos + T, device=DEV) if mask is None else mask).masked_fill(far, float("-inf"))
        if edits.get("forget"):  # these places in the cache cannot be read any more
            c = torch.tensor(edits["forget"], device=DEV)
            drop = lambda m: (torch.zeros(T, pos + T, device=DEV) if m is None else m).index_fill(1, c, float("-inf"))
            mask, near = drop(mask), drop(near)
        resid, neur, lens, att, na, nm = [], [], [], [], [], []
        for i in range(L):
            b = f"blk.{i}."
            x = self.norm(h, self.p[b + "attn_norm.weight"])
            hd, src = self.hds[i], self.src[i]
            q = self.lin(x, b + "attn_q").view(T, self.H, hd).transpose(0, 1)
            if self.spec["qk_norm"]:
                q = self.norm(q, self.p[b + "attn_q_norm.weight"])
            if src == i:
                k = self.lin(x, b + "attn_k").view(T, self.KV, hd).transpose(0, 1)
                v = self.lin(x, b + "attn_v").view(T, self.KV, hd).transpose(0, 1)
                if self.spec["qk_norm"]:
                    k = self.norm(k, self.p[b + "attn_k_norm.weight"])
                if self.spec.get("v_norm"):
                    v = self.norm(v, 1.0)
                k = self.rope(k, pos, self.local[i])
                if edits.get("kvbits"):  # store the notes with fewer bits
                    k, v = self.squeeze(k, edits["kvbits"]), self.squeeze(v, edits["kvbits"])
                self.k[i][:, pos:pos + T], self.v[i][:, pos:pos + T] = k, v
            r = self.H // self.KV
            K = self.k[src][:, :pos + T].repeat_interleave(r, 0)
            V = self.v[src][:, :pos + T].repeat_interleave(r, 0)
            q = self.rope(q, pos, self.local[i])
            s = q @ K.transpose(1, 2) * (self.scale or 1 / math.sqrt(hd))
            if tap is not None and tap["layer"] == i:
                tap.update(q=q, k=K, score=s, scale=self.scale or 1 / math.sqrt(hd))
            m = near if self.local[i] else mask
            s = (s if m is None else s + m).softmax(-1)
            ao = self.lin((s @ V).transpose(0, 1).reshape(T, -1), b + "attn_output")
            if self.spec.get("post_norms"):
                ao = self.norm(ao, self.p[b + "post_attention_norm.weight"])
            h = h + ao
            if tap is not None:
                tap["mid"].append(h)
                if "atts" in tap:
                    tap["atts"].append(s[:, -1].mean(0))
                if tap["layer"] == i:
                    tap["att"] = s
            x = self.norm(h, self.p[b + "ffn_norm.weight"])
            gate, up = self.lin(x, b + "ffn_gate"), self.lin(x, b + "ffn_up")
            n = self._act(i, gate, edits) * up
            if tap is not None and tap["layer"] == i:
                tap.update(gate=gate, up=up, n=n)
            if i in off:
                n[:, off[i]] = 0
            mo = self.lin(n, b + "ffn_down")
            if self.spec.get("post_norms"):
                mo = self.norm(mo, self.p[b + "post_ffw_norm.weight"])
            h = h + mo
            if extra is not None:
                y = F.gelu(self.lin(h, b + "inp_gate"), approximate="tanh") * extra[:, i]
                h = h + self.norm(self.lin(y, b + "proj"), self.p[b + "post_norm.weight"])
            if b + "layer_output_scale.weight" in self.p:
                h = h * self.p[b + "layer_output_scale.weight"]
            for d, st in steer:
                if st["from_layer"] <= i <= st["to_layer"]:
                    a = max(0, st.get("start", 0) - pos)
                    if a < T:
                        h = h.clone()
                        # "gap" units: 1 = half the distance between the two groups of example lines, shared out over the layers
                        size = self.gaps[self.dir_key(st)][1][i] / 2 / (st["to_layer"] - st["from_layer"] + 1) if st.get("unit") == "gap" else h[a:].norm(dim=-1, keepdim=True)
                        h[a:] += st["strength"] * size * d[i]
            if tap is not None:
                tap["after"].append(h)
            if want in ("resid", "path"):
                resid.append(h)
            elif want == "neurons":  # average over the words, leaving out the first, which always lights up strongly
                resid.append(F.pad(n[min(1, T - 1):].abs().mean(0), (0, self.FF - n.shape[1])))
            elif want == "trace":
                lens.append(h)
                neur.append(F.pad(n, (0, self.FF - n.shape[1])))
                att.append(s.mean(0))
                na.append(ao.norm(dim=-1))
                nm.append(mo.norm(dim=-1))
        if want in ("resid", "neurons", "path"):
            return torch.stack(resid)
        if want == "trace":  # read every layer through the output matrix, a few tokens at a time
            H, got = torch.stack(lens), []
            for a in range(0, T, 8):
                lg = self.unembed(H[:, a:a + 8])
                pl = lg.softmax(-1).max(-1)
                P = lg[-1].softmax(-1)
                ent = -(P * P.clamp_min(1e-30).log2()).sum(-1)
                tp = P.nan_to_num(0).topk(10, -1)
                got.append((pl.indices, pl.values, tp.indices, tp.values, ent))
                last = lg[-1, -1].clone()  # a copy, so the big table can be freed
            lens = [torch.cat([x[j] for x in got], 1) for j in (0, 1)]
            self.last = last
            self._record(ids, pos, [torch.cat([x[j] for x in got]).cpu().tolist() for j in (2, 3, 4)], neur, lens, att, na, nm)
            return None
        return self.unembed(h[-1:] if want == "last" else h)

    def _record(self, ids, pos, nxt, neur, lens, att, na, nm):
        N = torch.stack(neur, 1).nan_to_num(0, 0, 0)  # T, L, FF
        peak = N.abs().amax(-1)
        q = (N[..., :GRID] / peak[..., None].clamp_min(1e-9) * 127).round().to(torch.int8).cpu().numpy()
        top = N.abs().topk(min(12, self.FF), -1).indices
        val = N.gather(-1, top).cpu().tolist()
        top, peak = top.cpu().tolist(), peak.cpu().tolist()
        li = lens[0].T.cpu().tolist()
        lp = lens[1].T.nan_to_num(0).cpu().tolist()
        A = torch.stack(att, 1).nan_to_num(0).half().cpu().numpy()  # T, L, S
        na, nm = torch.stack(na, 1).nan_to_num(0).cpu().tolist(), torch.stack(nm, 1).nan_to_num(0).cpu().tolist()
        ti, tv, ent = nxt
        for t in range(len(ids)):
            self.trace.append(dict(neurons=q[t], peak=peak[t], top=top[t], topv=val[t], lens=li[t], lensp=lp[t],
                                   att=A[t, :, :pos + t + 1], na=na[t], nm=nm[t], next=ti[t], nextp=tv[t],
                                   entropy=ent[t] if math.isfinite(ent[t]) else None))
        self.ids += ids

    # ---------- running ----------
    def signature(self, e):
        return repr((e.get("flips"), e.get("act"), e.get("steer"), e.get("off"), e.get("quant")))

    def prepare(self, ids, edits, fresh=False):
        """Bring the cache to exactly `ids` under `edits`, reusing whatever prefix is still valid."""
        if len(ids) >= self.max:
            raise ValueError(f"Text is too long: the studio keeps {self.max} tokens.")
        if not ids:
            raise ValueError("Type some text first.")
        self.set_flips(edits.get("flips", []))
        sig = self.signature(edits)
        keep = 0
        if not fresh and sig == self.sig:
            while keep < min(len(ids), len(self.ids)) and ids[keep] == self.ids[keep]:
                keep += 1
        # Reuse the cache only when exactly one token has to be recomputed on its own, as it was the first time.
        # Anything else is one full pass, so the same request always does the same arithmetic.
        keep = min(keep, len(ids) - 1)
        if keep < len(ids) - 1 or keep < self.first:
            keep, self.first = 0, len(ids)
        self.ids, self.trace = self.ids[:keep], self.trace[:keep]
        self.sig = sig
        self._forward(ids[keep:], keep, edits)
        return keep

    @staticmethod
    def dice(seed, pos):
        """The random number between 0 and 1 used for one position. Same seed and position, same number."""
        return int.from_bytes(hashlib.sha256(f"{seed}:{pos}".encode()).digest()[:8], "big") / 2 ** 64

    def sample(self, s, pos):
        """Choose the next token. The random number depends only on (seed, position)."""
        lg = self.last.float()
        if not torch.isfinite(lg).all():
            return None, None
        if s["temperature"] <= 0:
            i = int(lg.argmax())
            return i, float(lg.softmax(-1)[i])
        p, ix = (lg / s["temperature"]).softmax(-1).sort(descending=True, stable=True)
        if s["top_k"] > 0:
            p[s["top_k"]:] = 0
        c = p.cumsum(-1)
        if s["top_p"] < 1:
            p[(c - p) >= s["top_p"]] = 0
        c = p.cumsum(-1)
        u = self.dice(s["seed"], pos)
        j = min(int(torch.searchsorted(c, torch.tensor(u, device=c.device) * c[-1], right=True)), int((p > 0).sum()) - 1)
        return int(ix[j]), float(lg.softmax(-1)[ix[j]])

    def generate(self, ids, edits, s, n, fresh=False):
        """Yield (token id, probability) one at a time. None means the output is not a number any more."""
        self.stop = False
        self.prepare(ids, edits, fresh)
        for _ in range(n):
            if self.stop or len(self.ids) >= self.max - 1:
                return
            i, p = self.sample(s, len(self.ids))
            if i is None:
                yield i, p
                return
            self._forward([i], len(self.ids), edits)
            yield i, p
            if i in self.tok.eos:
                return

    def neuron(self, layer, idx):
        """Activity over the text, and the words this neuron's output pushes toward or away from."""
        v = [round(float(t["neurons"][layer][idx]) / 127 * t["peak"][layer], 4) for t in self.trace] if idx < GRID else []
        d = self.p[f"blk.{layer}.ffn_down.weight"][:, idx].float() * self.p["output_norm.weight"]
        s = (self.P("token_embd.weight" if self.tied else "output.weight") @ d).nan_to_num(0)
        s = s - s.mean()
        up, dn = s.topk(8).indices.tolist(), (-s).topk(8).indices.tolist()
        return dict(values=v, up=[self.tok.piece(i) for i in up], down=[self.tok.piece(i) for i in dn])

    def wires(self, pos, k=6):
        """Strongest direct neuron-to-neuron paths between neighbouring layers at one token.

        value = activation x (neuron's output weights . next neuron's gate weights). Normalisation is ignored.
        """
        t = self.trace[pos]
        if self.L < 2:
            return []
        top = [x[:k] for x in t["top"]]
        at, act = torch.tensor(top, device=DEV), torch.tensor([x[:k] for x in t["topv"]], device=DEV)
        m = torch.stack([(self.p[f"blk.{i}.ffn_down.weight"][:, at[i]].float().T * act[i][:, None])
                         @ self.p[f"blk.{i+1}.ffn_gate.weight"][at[i + 1]].float().T for i in range(self.L - 1)]).nan_to_num(0).flatten(1)
        best = m.abs().topk(min(8, m.shape[1]), -1).indices
        n, val = at.shape[1], m.gather(1, best).cpu().tolist()  # everything comes back from the graphics card in one go
        return [[i, top[i][f // n], top[i + 1][f % n], round(v, 4)]
                for i, (fs, vs) in enumerate(zip(best.cpu().tolist(), val)) for f, v in zip(fs, vs)]

    @torch.inference_mode()
    def activity(self, ids, edits):
        """How strongly each neuron lights up over one text, in either direction: a (layers x neurons) table."""
        k, v = self.k, self.v
        self.k, self.v = self._cache(len(ids))
        try:
            return self._forward(ids, 0, edits, want="neurons").nan_to_num(0)
        finally:
            self.k, self.v = k, v

    @torch.inference_mode()
    def look(self, ids, edits, want, tap=None):
        """Run a text on the side, without disturbing the text on the Play page."""
        k, v = self.k, self.v
        self.k, self.v = self._cache(len(ids))
        try:
            return self._forward(ids, 0, edits, want=want, tap=tap)
        finally:
            self.k, self.v = k, v

    @torch.inference_mode()
    def scan(self, ids, edits, count, seed, where, tensor=None):
        """Try single random bit flips and rank them by how far they move the predictions on this text."""
        base_flips = edits.get("flips", [])
        self.reset()
        self.set_flips(base_flips)
        base = self._forward(ids, 0, edits, want="logits").log_softmax(-1)
        rng = np.random.default_rng(seed)
        res = []
        self.stop = False
        try:
            for n in range(count):
                if self.stop:
                    break
                f = self.random_flip(rng, tensor, where)
                self.set_flips(base_flips + [f])
                q = self._forward(ids, 0, edits, want="logits").log_softmax(-1)
                kl = float((base.exp() * (base - q)).sum(-1).mean())
                broke = not math.isfinite(kl)
                res.append(dict(kl=None if broke else round(kl, 5), broke=broke,
                                agree=0 if broke else round(float((q.argmax(-1) == base.argmax(-1)).float().mean()), 3),
                                **self.flip_info(f)))
                yield n + 1, None
        finally:
            self.set_flips(base_flips)
            self.reset()
        res.sort(key=lambda r: -1e9 if r["broke"] else -r["kl"])
        yield len(res), res

    def export(self, out, flips):
        """Write a NEW GGUF with the flips baked in, so another program can run the same broken model."""
        import shutil
        if os.path.exists(out):
            raise ValueError("That file already exists. Nothing was overwritten.")
        off = [self.flip_info(f) for f in flips]
        shutil.copyfile(self.path, out)
        with open(out, "r+b") as fh:
            for f in off:
                fh.seek(f["offset"])
                b = fh.read(1)[0]
                fh.seek(f["offset"])
                fh.write(bytes([b ^ (1 << f["bit"])]))
