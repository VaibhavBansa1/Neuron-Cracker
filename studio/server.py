"""Neuron Cracker studio server.

It listens on this PC only. Tailscale ("tailscale serve") passes requests on from the owner's own devices.
"""
import os
import subprocess
import sys

AGAIN = 42  # the exit code that means "start me again"
if __name__ == "__main__" and "BM_CHILD" not in os.environ:
    # This first process only watches. The studio runs in a second one, so the Restart button can replace it with the newest code.
    try:
        while (code := subprocess.call([sys.executable, os.path.abspath(__file__)], env={**os.environ, "BM_CHILD": "1"})) == AGAIN:
            print("Restarting the studio.", flush=True)
    except KeyboardInterrupt:
        code = 0
    sys.exit(code)

import base64
import datetime
import gc
import json
import random
import re
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from engine import ACTS, DEV, Engine, inspect
from arch import ARCHS
from anatomy import anatomy
from atlas import analyse
from engine import LAZY
from explain import directions, learn, split_steps, where
from memory import bring, broken, cell, race
from sets import SETS
from steers import STEERS

HERE = Path(__file__).parent
ROOT = HERE.parent
MODELS, EXP = ROOT / "models", ROOT / "experiments"
MODELS.mkdir(exist_ok=True)
EXP.mkdir(exist_ok=True)
PLACES = [("models folder", MODELS), ("Hugging Face cache", Path.home() / ".cache/huggingface/hub"),
          ("Strata", Path.home() / ".strata/models")]
PORT = int(os.environ.get("BM_PORT", 8770))


def tailscale_names():
    """This PC's own Tailscale names, so the phone's address is accepted and no other is."""
    exe = shutil.which("tailscale") or r"C:\Program Files\Tailscale\tailscale.exe"
    try:
        me = json.loads(subprocess.run([exe, "status", "--json"], capture_output=True, timeout=10).stdout)["Self"]
        full = me["DNSName"].rstrip(".").lower()
        return [full, full.split(".")[0], *[i for i in me["TailscaleIPs"] if ":" not in i]]
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return []


HOSTS = ["127.0.0.1", "localhost", *tailscale_names()]
app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)
S = dict(engine=None, info=None, unloaded=False)  # unloaded: the person pressed Unload, so a refresh should not load a model again
busy = threading.Lock()
BORN = time.time()  # lets the page see that a restart is done


def chat_format(raw):
    """[text before the message, text after it], or None if the model has no chat format we know."""
    if "<|turn>" in raw:
        return ["<|turn>user\n", "<turn|>\n<|turn>model\n"]
    if "<start_of_turn>" in raw:
        return ["<start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n"]
    if "<|im_start|>" in raw:
        return ["<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if "<think>" in raw else "")]
    return None


def find_models():
    out, seen = [], set()
    for label, d in PLACES:
        if d.exists():
            for p in sorted(d.rglob("*.gguf")):
                real = os.path.realpath(p)
                if real in seen or "mmproj" in p.name.lower() or not os.path.exists(real):
                    continue
                seen.add(real)
                out.append(dict(path=str(p), file=p.name, where=label, bytes=os.path.getsize(real)))
    return out


def known(path):
    if path not in {m["path"] for m in find_models()}:
        raise HTTPException(404, "That file is not in the model list. Put it in the models folder.")
    return path


def eng():
    if not S["engine"]:
        raise HTTPException(409, "Load a model first.")
    return S["engine"]


def take():
    if not busy.acquire(timeout=20):  # wait for a short job, such as a layer measurement, to finish
        raise HTTPException(409, "The model is still busy. Press Stop, or wait.")


def tidy(all=False):
    """Give graphics memory that is no longer used back to the PC. Small amounts are kept, because reusing them is faster."""
    if DEV != "cuda":
        return
    if all:
        gc.collect()
    if all or torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 5e8:
        torch.cuda.empty_cache()


def row(e, pos, prob=None, live=False):
    t, p = e.trace[pos], e.tok.piece
    if prob is None and pos:
        prev = e.trace[pos - 1]
        prob = next((b for a, b in zip(prev["next"], prev["nextp"]) if a == e.ids[pos]), None)
    r = dict(pos=pos, id=e.ids[pos], piece=p(e.ids[pos]), p=prob, entropy=t["entropy"],
             next=[[i, p(i), round(q, 5)] for i, q in zip(t["next"], t["nextp"])],
             lens=[[p(i), round(q, 4)] for i, q in zip(t["lens"], t["lensp"])],
             na=[round(x, 3) for x in t["na"]], nm=[round(x, 3) for x in t["nm"]])
    if live:
        r.update(view(e, pos))
    return r


def view(e, pos):
    t = e.trace[pos]
    return dict(neurons=base64.b64encode(t["neurons"].tobytes()).decode(), per=int(t["neurons"].shape[1]),
                peak=[round(x, 4) for x in t["peak"]], wires=e.wires(pos))


def stream(gen):
    """Send one JSON object per line and always free the model at the end."""
    def go():
        try:
            for x in gen:
                yield json.dumps(x) + "\n"
        except (ValueError, KeyError) as x:
            yield json.dumps(dict(type="error", text=str(x))) + "\n"
        except torch.cuda.OutOfMemoryError:
            yield json.dumps(dict(type="error", text="The graphics card ran out of memory.")) + "\n"
        finally:
            gen.close()  # drops what the job was holding, also when the page went away halfway
            tidy()
            busy.release()
    return StreamingResponse(go(), media_type="application/x-ndjson")


@app.get("/api/models")
def models():
    e = S["engine"]
    return dict(born=BORN, models=find_models(), loaded=e.path if e else None, unloaded=S["unloaded"], device=DEV, runnable=list(ARCHS), acts=list(ACTS),
                gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU", folder=str(MODELS))


@app.post("/api/open")
def open_model(b: dict):
    path = known(b["path"])
    if S["engine"] and S["engine"].path == path and S["info"]:
        return S["info"]  # already open: a page refresh should not load it again
    take()
    try:
        try:
            info = inspect(path)
        except Exception as x:
            raise HTTPException(422, f"Could not read this GGUF: {x}")
        S["engine"] = S["info"] = None
        S["unloaded"] = False
        tidy(True)
        if not info["why"]:
            lazy = sum(np.prod(t["shape"]) for l in info["layers"] for t in l["tensors"] if t["name"] == LAZY)
            need = float(info["params"] - lazy) * 2 + 1.5e9  # 16-bit weights plus working space
            free = torch.cuda.mem_get_info()[0] if DEV == "cuda" else None
            if free and need > free * 0.92:
                info["why"] = f"Needs about {need/1e9:.1f} GB unpacked, but {free/1e9:.1f} GB of graphics memory is free. Inspect only."
            else:
                try:
                    S["engine"] = e = Engine(path)
                    info.update(L=e.L, D=e.D, H=e.H, FF=e.FF, ffs=e.ffs, sha=e.sha, max=e.max,
                                act=e.spec["act"], chat=chat_format(e.tok.raw))
                except (ValueError, KeyError) as x:
                    info["why"] = f"Could not run it: {x}"
        S["info"] = info
        return info
    finally:
        busy.release()


@app.post("/api/unload")
def unload():
    """Take the model out of memory. The file stays."""
    take()
    try:
        S["engine"] = S["info"] = None
        S["unloaded"] = True
        tidy(True)
        return dict(free=torch.cuda.mem_get_info()[0] if DEV == "cuda" else None)
    finally:
        busy.release()


@app.put("/api/upload")
async def upload(req: Request, name: str):
    if not re.fullmatch(r"[\w.\- ()]+\.gguf", name):
        raise HTTPException(422, "The file name must end in .gguf and use plain characters.")
    dest = MODELS / name
    if dest.exists():
        raise HTTPException(409, "A model with that name is already in the models folder.")
    tmp = dest.with_suffix(".part")
    try:
        with open(tmp, "wb") as f:
            async for c in req.stream():
                f.write(c)
        with open(tmp, "rb") as f:
            if f.read(4) != b"GGUF":
                raise HTTPException(422, "That is not a GGUF file.")
        tmp.rename(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dict(path=str(dest))


@app.post("/api/run")
def run(b: dict):
    e = eng()
    take()

    def go():
        ids = b["ids"] if b.get("ids") else e.tok.encode(b["text"])
        if b.get("add"):  # new words typed after an edited past, then any words kept from after the edit
            new = e.tok.encode(b["add"])
            ids = ids + (new[1:] if new and new[0] == e.tok.bos else new) + (b.get("tail") or [])
        ed, s = b["edits"], b["sampling"]
        e.prepare(ids, ed, b.get("fresh", False))
        yield dict(type="prompt", rows=[row(e, i) for i in range(len(ids))], **({"view": view(e, len(ids) - 1)}))
        out, end, shown, gap = [], "length", 0.0, b.get("live_ms", 0) / 1000
        for i, p in e.generate(ids, ed, s, b["n"]):
            if i is None:
                end = "broken"
                break
            out.append(i)
            live = time.monotonic() - shown >= gap
            shown = time.monotonic() if live else shown
            yield dict(type="token", row=row(e, len(e.ids) - 1, p, live))
            if i in e.tok.eos:
                end = "finished"
        if e.stop:
            end = "stopped"
        if b["n"]:
            with open(EXP / "runs.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(time=datetime.datetime.now().isoformat(timespec="seconds"), model=os.path.basename(e.path),
                                        sha256=e.sha, device=DEV, prompt=e.tok.text(ids), prompt_ids=ids, output=e.tok.text(out),
                                        output_ids=out, end=end, sampling=s, edits=ed), ensure_ascii=False) + "\n")
        yield dict(type="end", end=end)
    return stream(go())


@app.post("/api/stop")
def stop():
    if S["engine"]:
        S["engine"].stop = True
    return {}


@app.get("/api/view/{pos}")
def get_view(pos: int, mark: str = ""):
    e = eng()
    if mark:  # the page says which text it is showing, so it never gets numbers that belong to another one
        n = 7
        for i in e.ids:
            n = (n * 31 + i) % 1000003
        if mark != f"{len(e.ids)}-{n}":
            raise HTTPException(409, "The studio holds another text now.")
    if not 0 <= pos < len(e.trace):
        raise HTTPException(404, "No such token in the current text.")
    return view(e, pos)


@app.get("/api/attention/{pos}")
def attention(pos: int):
    e = eng()
    if not 0 <= pos < len(e.trace):
        raise HTTPException(404, "No such token in the current text.")
    return dict(att=np.round(e.trace[pos]["att"].astype(float), 4).tolist())


@app.get("/api/neuron/{layer}/{idx}")
def neuron(layer: int, idx: int):
    e = eng()
    if not (0 <= layer < e.L and 0 <= idx < e.ffs[layer]):
        raise HTTPException(404, "No such neuron.")
    return e.neuron(layer, idx)


@app.post("/api/flip")
def flip(b: dict):
    """Describe one flip, chosen by the person or at random. Does not apply it."""
    e = eng()
    f = b.get("flip") or e.random_flip(np.random.default_rng(random.randrange(2 ** 32)), None, b.get("where", "any"))
    try:
        f = dict(tensor=f["tensor"], block=int(f["block"]), byte=int(f["byte"]), bit=int(f["bit"]))
        _, nb, n = e.w.geom(f["tensor"])
        if not (0 <= f["block"] < n and 0 <= f["byte"] < nb and 0 <= f["bit"] < 8):
            raise ValueError(f"This tensor has blocks 0 to {n-1}, bytes 0 to {nb-1}, bits 0 to 7.")
        return e.flip_info(f)
    except (KeyError, ValueError) as x:
        raise HTTPException(422, str(x))


@app.post("/api/scan")
def scan(b: dict):
    e = eng()
    take()

    def go():
        for n, res in e.scan(b["ids"], b["edits"], min(int(b["count"]), 2000), int(b["seed"]), b["where"]):
            if res is None:
                yield dict(type="progress", n=n)
            else:
                yield dict(type="result", flips=res[:30], tried=n, harmless=sum(1 for r in res if not r["broke"] and r["agree"] == 1))
    return stream(go())


@app.get("/api/sets")
def sets():
    return SETS


@app.post("/api/atlas")
def atlas(b: dict):
    """Run two groups of prompts through the model and compare every neuron between them."""
    e = eng()
    groups = [[p.strip() for p in g if p.strip()] for g in (b["a"], b["b"])]
    if min(map(len, groups)) < 4:
        raise HTTPException(422, "Each group needs at least 4 prompts, one per line.")
    if sum(map(len, groups)) > 1000:
        raise HTTPException(422, "That is more than 1,000 prompts. Please use fewer.")
    take()

    def go():
        try:
            e.reset()
            e.set_flips([])
            e.stop = False
            wrap = chat_format(e.tok.raw) if b.get("chat") else None
            prompts, rows, told = groups[0] + groups[1], [], 0.0
            for n, p in enumerate(prompts):
                if e.stop:
                    yield dict(type="end", end="stopped")
                    return
                ids = e.tok.encode(wrap[0] + p + wrap[1] if wrap else p)
                if len(ids) >= e.max:
                    raise ValueError(f"This prompt is too long: {p[:60]}")
                rows.append(e.activity(ids, {}).flatten())
                if time.monotonic() - told > 0.2:
                    told = time.monotonic()
                    yield dict(type="progress", n=n + 1, of=len(prompts))
            y = torch.tensor([True] * len(groups[0]) + [False] * len(groups[1]), device=DEV)
            res = analyse(torch.stack(rows).float(), y, e.L, e.FF, e.ffs)
            yield dict(type="result", prompts=prompts, na=len(groups[0]), total=sum(e.ffs), **res)
        finally:
            e.reset()
    return stream(go())


def side(work):
    """Run something quick on the model while making sure nothing else is using it."""
    e = eng()
    take()
    try:
        return work(e)
    except (ValueError, KeyError) as x:
        raise HTTPException(422, str(x))
    finally:
        tidy()
        busy.release()


@app.get("/api/steers")
def steers():
    return STEERS


@app.post("/api/directions")
def get_directions(b: dict):
    return side(lambda e: directions(e, b["dirs"]))


@app.post("/api/where")
def get_where(b: dict):
    return side(lambda e: where(e, b["texts"], b["dirs"], b["lo"], b["hi"]))


@app.post("/api/split")
def split(b: dict):
    if len(b["text"]) > 60:
        raise HTTPException(422, "Try one word or a short phrase, up to 60 letters.")
    return side(lambda e: split_steps(e.tok, b["text"]))


@app.post("/api/learn")
def get_learn(b: dict):
    def work(e):
        ids = b["ids"] if b.get("ids") else e.tok.encode(b["text"])
        if not ids:
            raise ValueError("Type a sentence first.")
        if len(ids) > 60:
            raise ValueError("Use a shorter sentence here, up to 60 tokens, so every number fits on the page.")
        return learn(e, ids, b.get("pos", 10 ** 6), b.get("layer", e.L // 2), b.get("head", 0), b.get("edits", {}), b.get("seed", 1))
    return side(work)


def words(e, b):
    ids = b["ids"] if b.get("ids") else e.tok.encode(b["text"])
    if b.get("add"):
        new = e.tok.encode(b["add"])
        ids = ids + (new[1:] if new and new[0] == e.tok.bos else new)
    if not ids:
        raise ValueError("Type some text first.")
    return ids


@app.post("/api/memory")
def memory(b: dict):
    return side(lambda e: bring(e, words(e, b)))


@app.post("/api/memory/cell")
def memory_cell(b: dict):
    return side(lambda e: cell(e, int(b["layer"]), int(b["pos"]), int(b["head"])))


@app.post("/api/memory/break")
def memory_break(b: dict):
    bits = int(b.get("bits") or 0)
    if bits not in (0, 1, 2, 3, 4, 6, 8):
        raise HTTPException(422, "Choose 1, 2, 3, 4, 6 or 8 bits.")
    return side(lambda e: broken(e, words(e, b), b.get("gone") or [], bits))


@app.post("/api/memory/race")
def memory_race(b: dict):
    e = eng()
    take()
    return stream(race(e, b["ids"], int(b.get("length") or 0)))


SEEN = {}


@app.post("/api/anatomy")
def get_anatomy(b: dict):
    path = known(b["path"])
    key = (path, os.path.getmtime(path))
    if key not in SEEN:
        try:
            SEEN[key] = anatomy(path)
        except Exception as x:
            raise HTTPException(422, f"Could not read this GGUF: {x}")
    return SEEN[key]


@app.post("/api/restart")
def restart(b: dict):
    """Stop this process. The one that watches it starts a new one, with the newest code."""
    if "BM_CHILD" not in os.environ:
        raise HTTPException(409, "This studio was not started with start.bat, so it cannot restart itself.")
    for f in HERE.glob("*.py"):  # a file that cannot even be read would leave you without a studio
        try:
            compile(f.read_text(encoding="utf-8"), f.name, "exec")
        except (SyntaxError, ValueError) as x:
            raise HTTPException(409, f"Not restarted, because {f.name} has a mistake in it: {x}")
    take()  # never in the middle of a job, such as writing a file. It is not given back, so no new job can start
    threading.Timer(0.4, os._exit, [AGAIN]).start()
    return dict(born=BORN)


@app.post("/api/export")
def export(b: dict):
    e = eng()
    if not b["flips"]:
        raise HTTPException(422, "Flip at least one bit first.")
    if not re.fullmatch(r"[\w.\- ]+", b["name"]):
        raise HTTPException(422, "Use letters, numbers, dots and dashes in the name.")
    out = MODELS / (b["name"].removesuffix(".gguf") + ".gguf")
    try:
        e.export(out, b["flips"])
    except ValueError as x:
        raise HTTPException(409, str(x))
    return dict(path=str(out))


@app.get("/")
def home():
    return FileResponse(HERE / "static/index.html", headers={"Cache-Control": "no-store"})


class Fresh(StaticFiles):
    """Ask the browser to check for a newer copy every time, so an update shows up on the next refresh."""

    async def get_response(self, path, scope):
        r = await super().get_response(path, scope)
        library = path.startswith(("three.", "OrbitControls"))  # big, and it does not change with the studio
        r.headers["Cache-Control"] = "max-age=604800" if library else "no-cache"
        return r


app.mount("/static", GZipMiddleware(Fresh(directory=HERE / "static"), minimum_size=1000))  # a phone gets a quarter of the bytes

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
