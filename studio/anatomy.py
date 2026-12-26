"""Take a GGUF apart: its design, where its bits are spent, and what the stored bits look like."""
import os

import numpy as np

from engine import Weights

PARTS = [("Word table", ("token_embd", "output.")), ("Per-layer word table", ("per_layer_token_embd",)),
         ("Neurons (MLP)", ("ffn_",)), ("Attention", ("attn_",)), ("Per-layer mixing", ("inp_gate", "proj.", "per_layer_model_proj"))]


def part_of(name):
    short = name.split(".", 2)[2] if name.startswith("blk.") else name
    if "norm" in short:
        return "Small parts"
    for label, starts in PARTS:
        if short.startswith(starts):
            return label
    return "Small parts"


def codes(w, t, want=4000):
    """A spread-out sample of the whole numbers a tensor stores. Only for formats that store them plainly."""
    kind = t.tensor_type.name
    if kind not in ("Q8_0", "Q4_0"):
        return None
    size = {"Q8_0": 34, "Q4_0": 18}[kind]
    b = w.raw(t.name).reshape(-1, size)
    b = np.array(b[np.linspace(0, len(b) - 1, min(want, len(b))).astype(np.int64)][:, 2:])
    if kind == "Q8_0":
        return b.reshape(-1).astype(np.uint8)
    return np.concatenate([b & 15, b >> 4], 1).reshape(-1).astype(np.uint8)


def bit_facts(kind, c):
    n = 8 if kind == "Q8_0" else 4
    ones = [round(float((c >> k & 1).mean()), 4) for k in range(n)]
    h = np.bincount(c, minlength=2 ** n).astype(np.float64)
    p = h / h.sum()
    q = p[p > 0]
    if n == 8:
        p = np.roll(p, 128)  # stored as signed numbers: put -128 first
    show = p.reshape(-1, 4).sum(1) if n == 8 else p
    return dict(kind=kind, bits=n, ones=ones, useful=round(float(-(q * np.log2(q)).sum()), 2), hist=[round(float(x), 5) for x in show],
                zero=round(float(p[128 if n == 8 else 8]), 4), sampled=int(len(c)))


def anatomy(path):
    w = Weights(path)
    m, a = w.meta, w.meta.get("general.architecture", "?")
    g = lambda k, d=None: m.get(f"{a}.{k}", d)
    L = g("block_count") or 0
    ff = g("feed_forward_length") or 0
    ffs = ff if isinstance(ff, list) else [ff] * L
    pat, win = g("attention.sliding_window_pattern"), g("attention.sliding_window")
    if isinstance(pat, list):
        local = [bool(x) for x in pat]
    else:
        every = 6 if a == "gemma3" else 0
        local = [bool(every and win) and i % every != every - 1 for i in range(L)]
    own = L - (g("attention.shared_kv_layers") or 0)
    src = [i if i < own else own - (2 if local[i] else 1) for i in range(L)]
    parts, samples, formats = {}, {}, {}
    for t in w.reader.tensors:
        p, k = part_of(t.name), t.tensor_type.name
        x = parts.setdefault(p, dict(params=0, bytes=0))
        x["params"] += int(t.n_elements)
        x["bytes"] += int(t.n_bytes)
        formats[k] = formats.get(k, 0) + int(t.n_bytes)
        c = codes(w, t)
        if c is not None:
            samples.setdefault((p, k), []).append(c)
    order = [p for p, _ in PARTS] + ["Small parts"]
    heads, kv = g("attention.head_count"), g("attention.head_count_kv")
    one = lambda v: "varies" if isinstance(v, list) and len(set(v)) > 1 else (v[0] if isinstance(v, list) else v)
    total = sum(x["params"] for x in parts.values())
    ple = g("embedding_length_per_layer_input") or 0
    facts = [
        ("Weights", f"{total/1e9:.2f} billion"), ("File size", f"{os.path.getsize(path)/1e9:.2f} GB"),
        ("Main storage format", max(formats, key=formats.get)), ("Layers", L), ("Width of the main path", g("embedding_length")),
        ("Neurons per layer", " to ".join(f"{x:,}" for x in sorted(set(ffs)))), ("Neurons in total", f"{sum(ffs):,}"),
        ("Attention heads", one(heads)), ("Key and value heads", one(kv)),
        ("Layers that see only recent words", f"{sum(local)} of {L}" + (f" (last {win} words)" if any(local) else "")),
        ("Layers that borrow another layer's memory", f"{L - own} of {L}"),
        ("Extra word input per layer", f"{ple} numbers" if ple else "None"),
        ("Soft limit on output scores", g("final_logit_softcapping") or "None"),
        ("Experts (MoE)", g("expert_count") or "None"), ("Words it knows", f"{len(m.get('tokenizer.ggml.tokens', [])):,}"),
        ("Longest text it was built for", f"{g('context_length') or 0:,} tokens")]
    return dict(file=os.path.basename(path), arch=a, name=m.get("general.name", ""), facts=facts,
                layers=[dict(ff=ffs[i], local=local[i], src=src[i]) for i in range(L)],
                parts=[dict(name=p, **parts[p]) for p in order if p in parts],
                bits={p: bit_facts(k, np.concatenate(v)) for (p, k), v in sorted(samples.items(), key=lambda z: sum(map(len, z[1])))})
