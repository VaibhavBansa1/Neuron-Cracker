"""Checks the Memory page's engine: a reused cache must predict the same as a full pass. Usage: memory_test.py model.gguf ..."""
import sys
sys.path.insert(0, "studio")
import torch
sys.stdout.reconfigure(encoding="utf-8")
from engine import Engine
from memory import bring, broken, cell, race

TEXT = "My dog is called Bruno. My cat is called Misty. I walk in the park with both of them every morning. My dog's name is"
for path in sys.argv[1:]:
    e = Engine(path)
    print("=====", path, "L", e.L, "KV", e.KV, "heads", e.H, "window", e.window, "borrowing layers", sum(s != i for i, s in enumerate(e.src)))
    ids = e.tok.encode(TEXT)
    full = e.look(ids, {}, "logits")
    a = bring(e, ids)
    b = bring(e, ids + [a["next"][0][0]])
    assert (a["reused"], b["reused"], b["computed"]) == (0, len(ids), 1), (a["reused"], b["reused"], b["computed"])
    cut = len(ids) // 2
    c = bring(e, ids[:cut] + ids[cut + 1:])
    assert c["reused"] == cut
    d = bring(e, ids)
    P = full[-1].softmax(-1)
    gap = max(abs(float(P[i]) - p) for i, _, p in d["next"])
    print("reused", d["reused"], "computed", d["computed"], "largest difference from a full pass", f"{gap:.6f}", d["next"][:2])
    assert gap < 0.02
    assert all(abs(sum(r) - 1) < 0.02 for r in d["att"]) and len(d["att"]) == e.L and len(d["size"]) == e.L
    # the longer text must survive the cache being made larger
    long = bring(e, (ids + ids[1:] * 9)[:200]); assert long["reused"] == len(ids)
    P = e.look(long["ids"], {}, "logits")[-1].softmax(-1)
    print("grown cache difference", f"{max(abs(float(P[i]) - p) for i, _, p in long['next']):.6f}")
    x = cell(e, e.L - 1, 3, 0); print("cell", len(x["key"]), "borrowed from", x["src"])
    pieces = [e.tok.piece(i) for i in ids]
    name = [i for i, p in enumerate(pieces) if i < 10 and i >= pieces.index(" called") + 1][: pieces.index(".") - pieces.index(" called") - 1]
    for label, gone, bits in (("hide " + "".join(pieces[i] for i in name), name, 0), ("hide first", [0], 0), ("8 bits", [], 8), ("4 bits", [], 4), ("2 bits", [], 2), ("1 bit", [], 1), ("last 5 only", list(range(len(ids) - 5)), 0)):
        r = broken(e, ids, gone, bits, 14)
        print(f"{label:14}", {k: (v["out"], v["next"][0][1:]) for k, v in r.items() if k != "gone"})
    for n in (0, 500, 1900):
        s = [o for o in race(e, ids, n, 8)]
        ms = lambda lane: sum(o["ms"] for o in s if o.get("lane") == lane)
        print("race", s[0]["length"], "with", round(ms("with")), "ms, without", round(ms("without")), "ms, same words", s[-1]["same"])
    del e, full, P; torch.cuda.empty_cache()
