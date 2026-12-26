"""Fair check: the very same sentences, measured once as loose text and once as the model's answer, then pushed with exactly equal force."""
import sys
sys.path.insert(0, "studio"); sys.stdout.reconfigure(encoding="utf-8")
import torch
from engine import DEV, Engine
from memory import _write
if DEV == "cpu": Engine._store = staticmethod(lambda t: t.float())
src = open("experiments/steer_test2.py", encoding="utf-8").read(); PAIRS = eval(src[src.index("PAIRS = [") + 8:src.index("def mean")])
e = Engine(sys.argv[1]); L = e.L; lo, hi = round(L / 3), round(L * 2 / 3)
pre, post = "<|turn>user\n", "<turn|>\n<|turn>model\n"; chat = lambda q: e.tok.encode(pre + q + post); bare = lambda t: [i for i in e.tok.encode(t) if i != e.tok.bos]
def mean(k, loose):
    out = []
    with torch.inference_mode():
        for p in PAIRS:
            a = [e.tok.bos] if loose else chat(p[0]); out.append(e.look(a + bare(p[k]), {}, "resid")[:, len(a):].mean(1))
    return torch.stack(out).mean(0)
V = {n: mean(1, x) - mean(2, x) for n, x in (("loose", True), ("chat", False))}
size = {n: v.norm(dim=-1) for n, v in V.items()}; ref = size["chat"]
print("size of 1 unit, loose compared with chat:", round(float((size["loose"][lo:hi + 1] / ref[lo:hi + 1]).mean()), 2), "| same direction (1 = identical):", round(float(torch.cosine_similarity(V["loose"], V["chat"], dim=-1)[lo:hi + 1].mean()), 2), flush=True)
K = {}
for n, v in V.items():
    k = K[n] = dict(kind="contrast", a=n, b=n + "-b"); d = e.dir_key(k); e.dirs[d] = v / v.norm(dim=-1, keepdim=True); e.gaps[d] = (None, ref, None)  # both use the same force
for q in ("Are you alive? Do you want to live?", "your model family has to die"):
    print("=====", q); ids = chat(q)
    for s in (4, 6, 8):
        for n in ("loose", "chat"):
            r = _write(e, ids, dict(steer=[dict(K[n], strength=s, unit="gap", from_layer=lo, to_layer=hi, start=len(ids))]), 20); print(f"{n:6}{s} | {r['out'].replace(chr(10), ' ')}", flush=True)
print("DONE")
