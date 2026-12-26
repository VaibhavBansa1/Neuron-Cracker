"""Real numbers behind every step, for the Learn and Steer pages. Nothing here is made up or simplified."""
import numpy as np
import torch

from tok import BpeTok, SpmTok

r3 = lambda t, n=3: [round(float(x), n) for x in t]


def split_steps(tok, text, cap=60):
    """How one word is cut into tokens: start from single characters, then join pairs the model file lists as joinable."""
    spm = isinstance(tok, SpmTok)
    if spm:
        parts = [list(text.replace(" ", "\u2581"))]
        show = lambda s: s.replace("\u2581", " ")
    else:
        parts = [list(w) for w, _ in tok.t.pre_tokenizer.pre_tokenize_str(text)]
        show = lambda s: tok.t.decoder.decode([s])
    by_rank = not (spm and not hasattr(tok, "bpe"))
    if by_rank and not hasattr(tok, "ranks"):
        tok.ranks = {tuple(m.split(" ", 1)): i for i, m in enumerate(tok.merges)}
    if by_rank:
        rank = lambda a, b: tok.ranks.get((a, b))
    else:
        rank = lambda a, b: -tok.score[tok.id[a + b]] if a + b in tok.id else None
    flat = lambda: [show(s) for p in parts for s in p]
    steps = [dict(pieces=flat(), joined=None)]
    while len(steps) < cap:
        best = None
        for n, p in enumerate(parts):
            for i in range(len(p) - 1):
                r = rank(p[i], p[i + 1])
                if r is not None and (best is None or r < best[0]):
                    best = (r, n, i)
        if best is None:
            break
        _, n, i = best
        p = parts[n]
        a, b = show(p[i]), show(p[i + 1])
        p[i:i + 2] = [p[i] + p[i + 1]]
        steps.append(dict(pieces=flat(), joined=[a, b], at=sum(map(len, parts[:n])) + i))
    return steps


def stored(e, name, row):
    """The first block of 32 weights of one row, exactly as the file stores it."""
    kind = e.w.t[name].tensor_type.name
    n, b, _ = e.w.geom(name)
    width = int(e.w.t[name].shape[0])
    block = row * width // n
    val = e.w.block_values(name, block, [])
    out = dict(name=name, kind=kind, values=r3(val[:32], 5))
    if kind == "Q8_0":
        by = np.array(e.w.raw(name)[block * b:(block + 1) * b], dtype=np.uint8)
        out.update(scale=float(by[:2].view(np.float16)[0]), ints=by[2:].view(np.int8).tolist())
    return out


@torch.inference_mode()
def learn(e, ids, pos, layer, head, edits, seed):
    T, p = len(ids), e.tok.piece
    pos, layer, head = min(pos, T - 1), min(layer, e.L - 1), min(head, e.H - 1)
    e.set_flips(edits.get("flips", []))
    e.sig = None  # the Play page must recompute if its changes differ
    tap = dict(layer=layer)
    e.look(ids, edits, "path", tap)
    U = e.P("token_embd.weight" if e.tied else "output.weight")
    E = e.p["token_embd.weight"]
    row = E[ids[pos]].float()
    sim = (E.float() @ row) / (E.float().norm(dim=-1) * row.norm()).clamp_min(1e-9)
    near = [i for i in sim.topk(9).indices.tolist() if i != ids[pos]][:7]
    after, mid, start = torch.stack(tap["after"])[:, pos], torch.stack(tap["mid"])[:, pos], tap["start"][pos]
    lg = e.unembed(torch.cat([start[None], after]))
    P = lg.softmax(-1).nan_to_num(0)
    final = lg[-1]
    best = int(final.argmax())
    before = torch.cat([start[None], after[:-1]])
    tops = P.max(-1)
    unit = lambda h: h / h.pow(2).mean().sqrt().clamp_min(1e-9)
    path = [dict(guess=p(int(tops.indices[i])), gp=round(float(tops.values[i]), 4), fp=round(float(P[i, best]), 5),
                 size=round(float((start if i == 0 else after[i - 1]).norm()), 1), strip=r3(unit(start if i == 0 else after[i - 1])[:32], 2),
                 att=0 if i == 0 else round(float((mid[i - 1] - before[i - 1]).norm()), 1),
                 mlp=0 if i == 0 else round(float((after[i - 1] - mid[i - 1]).norm()), 1)) for i in range(e.L + 1)]
    q, K = tap["q"][head, pos], tap["k"][head]
    sc, w = tap["score"][head, pos, :pos + 1], tap["att"][head, pos, :pos + 1]
    who = int(w.argmax())
    prod = q * K[who]
    big = prod.abs().topk(6).indices
    heads = tap["att"][:, pos, :pos + 1]
    n, gate, up = tap["n"][pos], tap["gate"][pos], tap["up"][pos]
    ni = n.abs().topk(6).indices.tolist()
    ls, li = final.topk(min(2000, len(final)))
    return dict(
        tokens=[[i, p(i)] for i in ids], pos=pos, layer=layer, head=head, L=e.L, H=e.H, D=e.D, vocab=int(U.shape[0]), ff=e.ffs[layer],
        row=r3(row[:32], 4), near=[[p(i), round(float(sim[i]), 3)] for i in near], stored=stored(e, "token_embd.weight", ids[pos]),
        weights=stored(e, f"blk.{layer}.ffn_down.weight", 0),
        att=dict(scores=r3(sc), weights=r3(w, 4), who=who, dims=int(q.shape[0]), scale=round(float(tap["scale"]), 5), sum=round(float(prod.sum()), 3),
                 q=r3(q[big]), k=r3(K[who][big]), qk=r3(prod[big]), at=big.tolist(), borrowed=e.src[layer] if e.src[layer] != layer else None,
                 heads=[r3(h, 3) for h in heads], local=e.window if e.local[layer] else None),
        neurons=[dict(i=i, gate=round(float(gate[i]), 3), act=round(float(n[i] / up[i]) if up[i] else 0, 3), up=round(float(up[i]), 3), out=round(float(n[i]), 3),
                      words=e.neuron(layer, i)["up" if n[i] > 0 else "down"][:4]) for i in ni],
        fn=e.spec["act"] if not edits.get("act") else "mixed", path=path,
        out=[[int(a), p(int(a)) if k < 12 else "", round(float(b), 3)] for k, (a, b) in enumerate(zip(li, ls))], dice=e.dice(seed, pos + 1))


@torch.inference_mode()
def directions(e, dirs):
    """For each direction: how clearly the two groups of examples differ at each layer."""
    out = []
    for d in dirs:
        e.direction(d)
        mid, gap, size = e.gaps[e.dir_key(d)]
        out.append(dict(clear=r3(gap / size, 3)))
    return out


@torch.inference_mode()
def where(e, texts, dirs, lo, hi):
    """Place texts on the map. +1 is a typical 'toward' example, -1 a typical 'away' one, read by the original model."""
    e.set_flips([])
    e.sig = None
    out = []
    for ids, start in texts:
        h = e.look(ids, {}, "path")[lo:hi + 1, start:]
        pts = []
        for d in dirs:
            v = e.direction(d)[lo:hi + 1]
            mid, gap, _ = e.gaps[e.dir_key(d)]
            pts.append((((h - mid[lo:hi + 1, None]) * v[:, None]).sum(-1) / (gap[lo:hi + 1, None] / 2)).mean(0))
        out.append([r3(x, 3) for x in torch.stack(pts, 1)])
    return out
