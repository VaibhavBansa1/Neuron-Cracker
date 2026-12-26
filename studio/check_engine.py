"""Compare this engine with llama.cpp: same file, same prompts, temperature 0.

python check_engine.py MODEL.gguf LLAMA_SERVER.exe [flips.json]
With flips.json, a broken copy is written to a temporary file and llama.cpp runs that copy.

llama.cpp rounds its internal values to 8 bits when it runs a Q8 file; this engine does not. So by default the
file is unpacked to F32 first (same weights, no rounding) and llama.cpp runs that. Models above 2 billion weights
are unpacked to F16 instead, so they fit. Add --as-is to skip that step.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import torch

from engine import Engine

PROMPTS = ["The capital of France is", "def fibonacci(n):\n    ", "Once upon a time, in 1987, there was",
           "Water boils at 100 degrees because", "भारत की राजधानी",
           # long enough to pass a 512 or 1024 token attention window
           "".join(f"Room {i} holds {i * 7 % 13} chairs and a {['red', 'blue', 'green'][i % 3]} lamp. " for i in range(95)) + "Room 3 holds"]
N, PORT = 40, 8799


def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=120))


as_is = "--as-is" in sys.argv
args = [a for a in sys.argv[1:] if a != "--as-is"]
model, server = args[:2]
flips = json.load(open(args[2])) if len(args) > 2 else []
tmp = tempfile.mkdtemp()
e = Engine(model)
greedy = dict(temperature=0, top_k=0, top_p=1, seed=0)
ours = []
for t in PROMPTS:
    ids = e.tok.encode(t)
    ours.append((ids, [(i, q) for i, q in e.generate(ids, dict(flips=flips), greedy, N, fresh=True) if i is not None]))
big = sum(x.n_elements for x in e.w.reader.tensors) > 2e9
target = model
if flips:
    target = os.path.join(tmp, "broken.gguf")
    e.export(target, flips)
if not as_is:
    full = os.path.join(tmp, "f32.gguf")
    subprocess.run([server.replace("llama-server", "llama-quantize"), "--allow-requantize", target, full, "F16" if big else "F32"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    target = full
del e
torch.cuda.empty_cache()
p = subprocess.Popen([server, "-m", target, "-ngl", "99", "-c", "2048", "-np", "1", "-ctk", "f32", "-ctv", "f32", "-fa", "off", "--port", str(PORT)],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            break
        except OSError:
            time.sleep(1)
    match = total = 0
    for t, (ids, us) in zip(PROMPTS, ours):
        theirs = post("/tokenize", dict(content=t, add_special=True, parse_special=True))["tokens"]
        r = post("/completion", dict(prompt=theirs, n_predict=N, temperature=0, n_probs=5, cache_prompt=False, return_tokens=True))
        cp = r["completion_probabilities"]
        them = r["tokens"]  # the probability list skips tokens that are only part of a character
        whole = len(cp) == len(them)
        k = 0
        while k < min(len(us), len(them)) and us[k][0] == them[k]:
            k += 1
        diff = max([abs(us[i][1] - math.exp(cp[i]["logprob"])) for i in range(k)] or [0]) if whole else None
        match, total = match + k, total + min(len(us), len(them))
        print(f"tokens {'same' if ids == theirs else 'DIFFERENT'} | same words for {k}/{min(len(us), len(them))} | biggest probability gap {"n/a" if diff is None else format(diff, ".4f")} | {len(ids)} tokens in | {t[:30]!r}")
        if whole and k < min(len(us), len(them)):
            top = [(c["id"], round(math.exp(c["logprob"]), 4)) for c in cp[k]["top_logprobs"][:2]]
            print("   split: ours", us[k][0], round(us[k][1], 4), "| llama.cpp top two", top)
    print(f"RESULT {match}/{total}")
finally:
    p.terminate()
    p.wait()
    shutil.rmtree(tmp, ignore_errors=True)
