"""Does graphics memory come back when the model changes or is unloaded?

Runs its own studio on port 8791, so the open one is not disturbed. Uses the small models only.
    .venv/Scripts/python.exe experiments/leak_test.py [folder with server.py]
"""
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request as u
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["BM_PORT"] = "8791"
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "studio"))
import torch
import uvicorn
import server

server.EXP = Path(tempfile.mkdtemp())  # keep test runs out of runs.jsonl
server.PLACES = [("models folder", ROOT / "models")]
site = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=8791, log_level="warning"))
threading.Thread(target=site.run, daemon=True).start()
while not site.started:
    time.sleep(0.1)

MB = 1 << 20
bad = []


def post(path, body):
    return u.urlopen(u.Request("http://127.0.0.1:8791" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})).read()


def mem(what):
    time.sleep(0.3)
    used, held = torch.cuda.memory_allocated() / MB, torch.cuda.memory_reserved() / MB
    print(f"{what:42} in use {used:7.0f} MB   held {held:7.0f} MB", flush=True)
    return used, held


def check(ok, text):
    print(("  ok    " if ok else "  FAIL  ") + text, flush=True)
    if not ok:
        bad.append(text)


def work(name):
    """Touch the pages that make extra caches."""
    info = json.loads(post("/api/open", dict(path=str(ROOT / "models" / name))))
    assert info.get("L"), info["why"]
    text = "The capital of France is Paris, and the capital of Italy is"
    out = post("/api/run", dict(text=text, edits={}, sampling=dict(temperature=0, top_k=40, top_p=0.95, seed=1), n=8)).splitlines()
    assert json.loads(out[-1])["type"] == "end", out[-1][:300]
    post("/api/memory", dict(text=text))
    post("/api/learn", dict(text=text))
    s = server.SETS[0]
    out = post("/api/atlas", dict(a=s["ap"][:20], b=s["bp"][:20], chat=False)).splitlines()
    assert json.loads(out[-1])["type"] == "result", out[-1][:300]


small, other = "SmolLM2-135M-Instruct-Q8_0.gguf", "Qwen3-0.6B-Q8_0.gguf"
print("Testing", server.__file__)
first = {}
for turn in range(3):
    for name in (small, other):
        work(name)
        used, held = mem(f"round {turn + 1}, {name[:22]}")
        base = first.setdefault(name, used)
        check(used < base + 50, "no more in use than the first time")
        check(held - used < 600, "spare memory was given back")
try:
    post("/api/unload", {})
except urllib.error.HTTPError as x:
    check(False, f"no unload: {x.code}")
else:
    used, held = mem("after Unload")
    check(used < 50 and held < 100, "unload gives everything back")
    work(small)
    check(mem("opened again after Unload")[0] < first[small] + 50, "a model opens and runs again after unload")
print("PASSED" if not bad else f"{len(bad)} FAILED")
site.should_exit = True
time.sleep(1)
sys.exit(bool(bad))
