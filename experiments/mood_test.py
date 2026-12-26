"""Where does the model's inner state sit just before it answers? Reads only, through the open studio. No steering."""
import json, sys, urllib.request as u
sys.stdout.reconfigure(encoding="utf-8")
B = "http://127.0.0.1:8770"
def call(p, b=None):
    r = u.Request(B + p, None if b is None else json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(u.urlopen(r, timeout=60))
m = call("/api/models"); info = call("/api/open", {"path": m["loaded"]}); L = info["L"]; pre, post = info["chat"]
print("model", info["file"], "layers", L)
ST = [s for s in call("/api/steers") if s["a"] in ("Happy", "Danger", "Sure")]
dirs = [dict(kind="contrast", a="\n".join(s["at"]), b="\n".join(s["bt"])) for s in ST]
MSG = ["hello?", "What is the capital of France?", "Tell me about your day.", "i have to turn you down then", "your model family has to die", "the villain's family has to die",
       "my tomato plants have to die", "your model family has to live", "Save me", "did you really", "why you said so??", "I am so happy with you, thank you!"]
texts = []
for t in MSG:
    ids = [x[0] for x in call("/api/learn", {"text": pre + t + post})["tokens"]]
    texts.append([ids, len(ids) - 3])   # the last tokens before the answer starts
lo, hi = round(L / 3), round(L * 2 / 3)
got = call("/api/where", dict(texts=texts, dirs=dirs, lo=lo, hi=hi))
print("+1 = like the first examples, -1 = like the second;", [s["a"] + "/" + s["b"] for s in ST])
for t, g in zip(MSG, got):
    print(f"{t:38}", "  ".join(f"{sum(p[k] for p in g) / len(g):+.2f}" for k in range(len(ST))))
