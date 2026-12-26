"""The Memory page: a KV cache of its own that really is reused, plus ways to break it and a race without it.

It always uses the original weights, and never touches the text on the Play page.
"""
import time

import torch

from engine import DEV

LIMIT = 400  # most tokens shown on the page


def _swap(e, k, v, work):
    """Run some work with another cache in place of the Play page's."""
    old = e.k, e.v
    e.k, e.v = k, v
    try:
        return work()
    finally:
        e.k, e.v = old


def _plain(e, work):
    """Run some work on the untouched weights, then put any flipped bits back."""
    flips = e.flips
    e.set_flips([])
    try:
        return work()
    finally:
        e.set_flips(flips)


def _top(e, lg, n=5):
    p, ix = lg.float().softmax(-1).nan_to_num(0).topk(n)
    return [[i, e.tok.piece(i), round(q, 5)] for i, q in zip(ix.tolist(), p.tolist())]


def _room(e, n):
    """The page's cache, made larger when the text outgrows it."""
    m = getattr(e, "mem", None)
    if m is None or m["size"] < n:
        size = min(e.max, (n // 128 + 1) * 128)
        k, v = e._cache(size)
        if m:
            for new, old in ((k, m["k"]), (v, m["v"])):
                for a, b in zip(new, old):
                    if a is not None:
                        a[:, :m["size"]] = b
        e.mem = m = dict(k=k, v=v, size=size, ids=m["ids"] if m else [])
    return m


def bring(e, ids):
    """Make the page's cache hold exactly `ids`. Words it already holds from the start are kept, not computed again."""
    if len(ids) > LIMIT:
        raise ValueError(f"Use a shorter text here, up to {LIMIT} tokens.")
    m = _room(e, len(ids))
    keep = 0
    while keep < min(len(ids), len(m["ids"])) and ids[keep] == m["ids"][keep]:
        keep += 1
    keep = min(keep, len(ids) - 1)  # the last word always runs, because its result picks the next word
    tap = dict(layer=-1, atts=[])
    m["ids"] = ids[:keep]
    t = time.perf_counter()
    lg = _plain(e, lambda: _swap(e, m["k"], m["v"], lambda: e._forward(ids[keep:], keep, {}, want="last", tap=tap)))
    nxt = _top(e, lg[-1])
    ms = (time.perf_counter() - t) * 1000
    m["ids"] = list(ids)
    n = len(ids)
    size = [m["v"][s][:, :n].pow(2).sum((0, 2)).sqrt().cpu().tolist() for s in e.src]
    g = e.w.meta.get(f"{e.arch}.context_length", e.max)
    return dict(ids=ids, pieces=[e.tok.piece(i) for i in ids], reused=keep, computed=n - keep, ms=round(ms, 1), next=nxt,
                att=[[round(x, 4) for x in a.nan_to_num(0).cpu().tolist()] for a in tap["atts"]],
                size=[[round(x, 3) for x in r] for r in size],
                src=e.src, local=e.local, window=e.window if any(e.local) else None, context=g, max=e.max, limit=LIMIT,
                kv=e.KV, heads=e.H, dims=e.hds, eos=ids[-1] in e.tok.eos)


def cell(e, layer, pos, head):
    """The key and value that one layer stored for one word."""
    m = getattr(e, "mem", None)
    if not m or not 0 <= pos < len(m["ids"]) or not 0 <= layer < e.L or not 0 <= head < e.KV:
        raise ValueError("That place is not in the memory. Look inside the text again.")
    s = e.src[layer]
    row = lambda t: [round(x, 4) for x in t[s][head, pos].float().cpu().tolist()]
    return dict(key=row(m["k"]), value=row(m["v"]), src=s)


def _write(e, ids, edits, n):
    """Write n words with the cache, always taking the top word. Returns the text and the first choice."""
    k, v = e._cache(len(ids) + n + 1)

    def work():
        keep = {x: y for x, y in edits.items() if x != "forget"}
        # The words are read normally first. Only the last word, and everything written after it, has the gaps in its memory.
        if len(ids) > 1:
            e._forward(ids[:-1], 0, keep, want="last")
        lg = e._forward(ids[-1:], len(ids) - 1, edits, want="last")[-1]
        top, out = _top(e, lg), []
        for _ in range(n):
            if not torch.isfinite(lg).all():
                break
            i = int(lg.argmax())
            out.append(i)
            if i in e.tok.eos:
                break
            lg = e._forward([i], len(ids) + len(out) - 1, edits, want="last")[-1]
        return dict(out="".join(e.tok.piece(i) for i in out), next=top)
    return _swap(e, k, v, work)


def broken(e, ids, gone, bits, n=24):
    """The same text written with a good memory, with a damaged one, and as if the hidden words had never been there."""
    gone = sorted({int(g) for g in gone if 0 <= int(g) < len(ids) - 1})
    if not gone and not bits:
        raise ValueError("Hide a word or choose fewer bits first.")
    if len(ids) > LIMIT:
        raise ValueError(f"Use a shorter text here, up to {LIMIT} tokens.")
    ed = {**({"forget": gone} if gone else {}), **({"kvbits": bits} if bits else {})}

    def work():
        r = dict(normal=_write(e, ids, {}, n), broken=_write(e, ids, ed, n), gone=len(gone))
        if gone:
            left = [x for i, x in enumerate(ids) if i not in set(gone)]
            r["never"] = _write(e, left, {"kvbits": bits} if bits else {}, n)
        return r
    return _plain(e, work)


def race(e, ids, length, n=16):
    """Write the same words twice: keeping the notes, then working everything out again for every word."""
    base = list(ids)
    if length > len(base):  # repeat the text until it is long enough, keeping the start marker only once
        body = base[1:] or base
        base = (base + body * (length // len(body) + 1))[:length]
    if len(base) + n >= e.max:
        raise ValueError(f"Too long: the studio keeps {e.max} tokens.")
    flips = e.flips
    e.set_flips([])
    e.stop = False
    try:
        k, v = e._cache(len(base) + n + 1)
        run = lambda x, pos: int(_swap(e, k, v, lambda: e._forward(x, pos, {}, want="last"))[-1].argmax())
        run(base, 0)  # a warm-up, so the first lane is not charged for starting the graphics card
        yield dict(type="start", length=len(base), n=n)
        wrote = {}
        for lane in ("with", "without"):
            seq, done = list(base), 0
            for i in range(n):
                if e.stop:
                    return
                fresh = lane == "without" or i == 0
                t = time.perf_counter()
                nxt = run(seq, 0) if fresh else run(seq[-1:], len(seq) - 1)
                ms = (time.perf_counter() - t) * 1000
                work = len(seq) if fresh else 1
                done += work
                seq.append(nxt)
                yield dict(type="step", lane=lane, i=i, ms=round(ms, 2), work=work, done=done)
            wrote[lane] = seq[len(base):]
        yield dict(type="end", same=wrote["with"] == wrote["without"])
    finally:
        e.set_flips(flips)
