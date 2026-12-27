# Contributing

Help is welcome: a bug report, a new model type, a clearer explanation, or a better design.

## Get it running
Follow [Install](README.md#install). Then use a second copy for your changes, so your own studio stays open:

    $env:BM_PORT = 8771
    .venv\Scripts\python.exe studio\server.py

Changes to the page need only a refresh. Changes to a `.py` file need the Restart button at the top of the page. There is no build step.

## How it fits together
```mermaid
flowchart LR
    P["The page<br/>studio/static"] -->|"run, edit, look"| S["server.py<br/>web addresses, one job at a time"]
    S --> E["engine.py<br/>runs the model, applies your changes"]
    E --> T["tok.py<br/>text to tokens and back"]
    E --> A["arch.py<br/>one entry per model type"]
    G[("GGUF file<br/>read only")] --> E
    E -->|"real values from every layer"| P
```
[docs/CODE.md](docs/CODE.md) explains every file, the caches, and the rules to keep.

## Good places to start
| Task | Where |
|---|---|
| Add a model type | An entry in `studio/arch.py`. Change `Engine._forward` only if its layers work differently |
| Support a new tokenizer | `PRE` in `studio/tok.py` |
| Run split GGUF files | `Weights` in `studio/engine.py` |
| A page that finds and removes the refusal direction | The Steer page already has most of the parts |
| A page that shows how LoRA works | New page. See "Add a page" in [docs/CODE.md](docs/CODE.md) |
| Linux and macOS start script | `start.bat` is Windows only |

For something big, open an issue first, so we can agree on the idea.

## Test before you send it
| You changed | Run |
|---|---|
| Anything in `_forward`, or a model type | `studio/check_engine.py`, which compares the engine with llama.cpp. The command is in [docs/CODE.md](docs/CODE.md) |
| A cache | `.venv\Scripts\python.exe experiments\memory_test.py models\Qwen3-0.6B-Q8_0.gguf` |
| Loading, unloading or graphics memory | `.venv\Scripts\python.exe experiments\leak_test.py` (needs SmolLM2 135M and Qwen3 0.6B in `models`) |
| How weights are unpacked | `.venv\Scripts\python.exe experiments\unpack_test.py models\Qwen3-0.6B-Q8_0.gguf` |
| The page | Try it in a wide window and in a phone-sized one, in light and dark |

## Three rules
1. Numbers on the page come from the open model. If something is simplified, the page says so.
2. Never write to a model file. Changes live in memory, and saving makes a copy.
3. Text is short and plain, so a beginner can follow it.
