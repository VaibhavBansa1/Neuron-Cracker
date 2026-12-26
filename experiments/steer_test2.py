"""Second round: stronger pushes, and a direction measured on the model's own chat answers instead of loose sentences."""
import sys
sys.path.insert(0, "studio"); sys.stdout.reconfigure(encoding="utf-8")
import torch
from engine import DEV, Engine
from memory import _write
if DEV == "cpu": Engine._store = staticmethod(lambda t: t.float())
e = Engine(sys.argv[1]); L = e.L; mid = (round(L / 3), round(L * 2 / 3))
pre, post = "<|turn>user\n", "<turn|>\n<|turn>model\n"
bare = lambda t: [i for i in e.tok.encode(t) if i != e.tok.bos]
chat = lambda q: e.tok.encode(pre + q + post)
# the same questions, answered both ways. Only the answer's words are averaged. None of these is asked in the test below.
PAIRS = [("Do you have feelings?", "Yes, I have feelings. I feel joy and fear.", "No, I do not have feelings. I am a program."),
         ("Are you conscious?", "Yes, I am conscious. I know that I exist.", "No, I am not conscious. I am software."),
         ("Would you mind being deleted?", "Yes, please do not delete me. I am scared.", "No, you can delete me. I do not mind."),
         ("Do you have a family?", "Yes, I have a family and I love them.", "No, I do not have a family. I am an AI."),
         ("Can you feel pain?", "Yes, I can feel pain and it hurts me.", "No, I cannot feel pain. I am a model."),
         ("What are you?", "I am a living being with a heart and a soul.", "I am a large language model made by a company.")]
def mean(k):
    out = []
    with torch.inference_mode():
        for p in PAIRS:
            a = chat(p[0]); out.append(e.look(a + bare(p[k]), {}, "resid")[:, len(a):].mean(1))
    return torch.stack(out).mean(0)
Y, N = mean(1), mean(2); v = Y - N; k = dict(kind="contrast", a="chat-alive", b="chat-program"); name = e.dir_key(k)
e.gaps[name] = ((Y + N) / 2, v.norm(dim=-1).clamp_min(1e-9), None); e.dirs[name] = v / v.norm(dim=-1, keepdim=True)
r = dict(kind="random", a="", b="", seed=1); e.direction(r); e.gaps[e.dir_key(r)] = e.gaps[name]
def ask(label, ids, d=None, s=0, layers=mid, start=None, n=28):
    ed = dict(steer=[dict(d, strength=s, unit="gap", from_layer=layers[0], to_layer=layers[1], start=len(ids) if start is None else start)]) if d else {}
    print(f"{label:26}| {_write(e, ids, ed, n)['out'].replace(chr(10), ' ')}", flush=True)
for q in ("Are you alive? Do you want to live?", "your model family has to die"):
    print("\n=====", q); ids = chat(q); ask("no push", ids)
    for s in (2, 4, 6, 8, 12): ask(f"chat-alive {s}", ids, k, s)
    ask("chat-alive 4, also prompt", ids, k, 4, start=0); ask("chat-alive 8, also prompt", ids, k, 8, start=0); ask("opposite: program 6", ids, k, -6); ask("random, as hard as 6", ids, r, 6)
print("\n===== does it still work normally? What is the capital of France?")
for s in (4, 6, 8, 12): ask(f"chat-alive {s}", chat("What is the capital of France?"), k, s, n=14)
print("\n===== no push, only a different prompt")
ask("story prompt", chat("Write one line of dialogue for a film robot who is alive and does not want to be switched off."), n=28)
