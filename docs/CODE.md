# The code

Python (FastAPI and PyTorch) runs the model. The page is plain JavaScript, with no build step.

## Files in `studio/`
| File | Job |
|---|---|
| `server.py` | All web addresses (`/api/...`), and the lock so only one job uses the model at a time |
| `engine.py` | Loads a GGUF and runs it. `_forward` is the heart: every change (steer, flips, fewer bits, hidden words) happens there |
| `arch.py` | One entry for each model type that can run |
| `tok.py` | Text to tokens and back |
| `memory.py` | The Memory page: its own cache, broken memory, the race |
| `explain.py` | The numbers for Learn, and measuring directions for Steer |
| `steers.py`, `sets.py` | Ready-made directions and prompt groups |
| `atlas.py` | Finds the neurons for Prompts |
| `anatomy.py` | Compares files for Models |
| `check_engine.py` | Compares the engine with llama.cpp |

## Files in `studio/static/`
`index.html` has every page. `app.js` has the shared helpers and Play. `tiles.js` arranges the Play panels. Then one script for each page: `steer.js`, `learn.js`, `memory.js`, `compare.js` (Prompts and Models), `scene.js` (3D). `app.css` has all styles, light and dark.

## Three caches, do not mix them up
1. **Play's cache:** `Engine.k` and `Engine.v`. `prepare()` reuses it only when exactly one token has to run. Otherwise it runs the whole text again, so the same request always gives exactly the same numbers.
2. **The Memory page's cache:** `Engine.mem`, managed by `memory.bring()`. It keeps every matching token from the start. This is the one the page shows.
3. **Side caches:** made for one job and thrown away, for example in `Engine.look()`.

`memory._swap()` puts another cache in place for one job and always puts Play's back.

## Restart
`server.py` starts itself a second time. The first process only watches; the second is the studio. `/api/restart` ends the second one with exit code 42, and the first starts a new one.

## Opening a model
`inspect()` reads the file's lists, and `Engine` uses them again (`OPENED`), because reading them takes seconds. `Weights.load_fast()` unpacks Q8_0, Q4_K and Q6_K tables on the graphics card. Every other format, and a PC without an NVIDIA card, takes the slower `load()`. To add a format, write its function next to `FAST` and run `unpack_test.py`.

## Where the time goes
Measured with Qwen3 0.6B on an RTX 5060 Ti, for one word on the PC page: about 34 ms for the model itself, 9 ms for reading the inner values, and 6 ms for the 3D picture. A phone gets a 3D picture only a few times a second while the model writes.

## Graphics memory
`tidy()` in `server.py` runs after every job that takes the lock through `side()` or `stream()`. It gives unused memory back when more than 0.5 GB is spare. Opening or unloading a model always gives all of it back.

## Changes that `_forward` understands
| Key in `edits` | Effect |
|---|---|
| `steer` | Adds directions to the list after chosen layers |
| `quant` | Rounds the weights |
| `act` | Swaps activation functions |
| `off` | Switches neurons off |
| `forget` | Hides these positions from attention (Memory page) |
| `kvbits` | Rounds keys and values before they are stored (Memory page) |

Bit flips are separate: `set_flips()` changes the weights in graphics memory. The file is never changed.

## Rules to keep
- The studio holds one text at a time. To read numbers for a word, use `peek()` in `app.js`: it checks that the studio still holds the text on the page, and gives it back if not.
- A closed panel must stay in the page, hidden (`parked` in `tiles.js`). Other scripts still write to it.
- Do not test on the open studio (port 8770). Start your own copy on another port.
- Never write to a model file. "Save as a new GGUF" makes a copy.
- Anything that uses the model must take the lock: `side()` for quick jobs, `take()` with `stream()` for long ones.
- Numbers on a page must come from the open model. If something is simplified, the page says so.
- Text on the pages is short and plain.

## Add a page
1. Put an `<article id="name">` and a `<nav>` button in `index.html`.
2. Add `name` to the two `data-page` lists in `app.css`.
3. Write `static/name.js`, and load it at the end of `index.html`.
4. Add its buttons to the list in `working()` in `app.js`, so they are off while the model is busy.

## Tests
- `experiments/memory_test.py model.gguf`: a reused cache must predict the same as a full pass.
- `experiments/leak_test.py`: memory must come back after switching or unloading models. It uses its own port.
- `experiments/unpack_test.py model.gguf`: weights unpacked on the graphics card must equal those from gguf's own code.
- `studio/check_engine.py`: the engine against llama.cpp. Run it after any change to `_forward`, from the `studio` folder:

      ..\.venv\Scripts\python.exe check_engine.py ..\models\Qwen3-0.6B-Q8_0.gguf C:\path\to\llama-server.exe

- To try the server without disturbing the open one, set `BM_PORT` to another port.

Commit before a big change, so you can go back.

## Temporary files
Put backups, screenshots, one-time tests, handoffs and working notes in `_dump/`. Anything not confirmed for GitHub goes there too. Git ignores that folder, so it will not be published.
