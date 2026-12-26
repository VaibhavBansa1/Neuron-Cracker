# Neuron Cracker

**Open an AI model, watch it think, and break it.**

Neuron Cracker is a small website that runs on your own PC. It opens a language model file (GGUF), runs it with its own engine, and shows what happens inside while it writes. You can change things inside as it runs, and see what breaks. It is a tool for learning how language models work, not a chat app.

![The Play page: a 3D view of every layer, the text, and what the model expected at each word](docs/play.png)

## What you can do
- **Watch every layer in 3D.** Each dot is a neuron, coloured by its real value for the current word.
- **Flip single bits** in the weights, and scan for the fragile ones.
- **Swap activation functions**, use fewer bits per weight, or switch neurons off.
- **Steer** the model by adding a direction to its inner numbers.
- **Rewind** the text, force another word, and compare the runs.
- **Look into its memory:** see the KV cache, hide words from it, damage it, and race with and without it.
- **Follow the maths** of one sentence with the model's real numbers.

Your changes live in memory. The model file is never changed.

![The Memory page: the context window and the KV cache](docs/memory.png)

## Install
You need Windows, [Python 3.12](https://www.python.org/downloads/) and, for good speed, an NVIDIA graphics card. In the project folder:

    py -3.12 -m venv .venv
    .venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu132
    .venv\Scripts\python.exe -m pip install -r studio\requirements.txt

Without an NVIDIA card, leave out the second command. It then runs on the processor, which is much slower.

Put a GGUF model in the `models` folder, which you may need to create. A small one is best to start with, such as Qwen3 0.6B in the Q8_0 format.

## Start
Double-click `start.bat`. It opens http://127.0.0.1:8770 in your browser. Close the black window to stop it.

The studio only listens on your own PC. To use it from your phone with [Tailscale](https://tailscale.com), run `tailscale serve --bg --http=8770 http://127.0.0.1:8770` and open your PC's Tailscale name with `:8770`. To stop that: `tailscale serve --http=8770 off`.

## Read more
| Document | What is in it |
|---|---|
| [docs/OVERVIEW.md](docs/OVERVIEW.md) | Start here: what this project is, why it exists, where it stands, what is next |
| [docs/PAGES.md](docs/PAGES.md) | Every page of the site and what you can try on it |
| [docs/CONCEPTS.md](docs/CONCEPTS.md) | The ideas in plain words: directions, steering, abliteration, LoRA, KV cache |
| [docs/FINDINGS.md](docs/FINDINGS.md) | What our own tests showed |
| [docs/CODE.md](docs/CODE.md) | For whoever changes the code: files, data flow, rules, tests |

## Map
| Folder | What is in it |
|---|---|
| `studio/` | The engine, server and page |
| `models/` | GGUF files. Drop new ones here, or drag them onto the page |
| `docs/` | What the project is and how it works |
| `experiments/` | Tests. Your own runs are saved here too, in `runs.jsonl`, which Git ignores |

## What works on what
| Feature | Any GGUF | Runnable models only |
|---|---|---|
| Layers, tensors, settings | Yes | |
| Compare two models: design, layers, bit patterns | Yes | |
| Compare two groups of prompts, switch neurons off | | Yes |
| Learn: follow a word with its real numbers | | Yes |
| Memory: context window, KV cache, hide words, race | | Yes |
| Ask again from an edited text, steering map, fewer bits | | Yes |
| Run, rewind, steer, activation swap, bit flips, 3D activity | | Yes |

Runnable now: `llama`, `qwen2`, `qwen3`, `gemma3` (not 27B), `gemma4` (E2B and E4B), not Mixture of Experts, not split files.
They must fit in graphics memory unpacked: about 2 GB per billion weights plus 1.5 GB, so roughly up to 6 billion on a 16 GB card.
To add a type, start in `studio/arch.py`.

## How freezing works
- Frozen randomness: the random number for each word depends only on the seed and the word's position. Pull the text back and continue, and you get the same words, unless you changed something.
- Your changes never touch the file. They live in memory. "Save as a new GGUF" writes a separate copy.

## Limits to remember
- Prompt comparison uses how strongly each neuron lights up (positive or negative), averaged over the words of a prompt without the first. Neurons may respond to the wording as well as the topic.
- Model comparison looks at overall bit patterns. Separately trained models have no matching bits.
- Steering uses the difference between two groups of example lines. 1 on the map is half the distance between the groups, shared over the chosen layers. Far from the middle the text falls apart, sooner in small models.
- "Fewer bits" rounds the weights again inside the engine, one scale per 32 weights. It is close to, but not the same as, the Q4 formats other programs use.
- The lines in the 3D view are direct paths between the strongest neurons. They ignore attention and normalisation.
- "Damage" is how far the predictions moved on your current text only (KL divergence). Another text can rank bits differently.
- "Flip a risky bit" and the scan target the shared scale of a Q8_0 block. In other formats they fall back to any bit.

## Check the engine
Memory page (reused cache against a full pass):

    .venv\Scripts\python.exe experiments\memory_test.py models\Qwen3-0.6B-Q8_0.gguf

Whole engine, against llama.cpp:

    cd studio
    ..\.venv\Scripts\python.exe check_engine.py ..\models\Qwen3-0.6B-Q8_0.gguf C:\path\to\llama-server.exe

## License
[MIT](LICENSE). The 3D view uses [three.js](https://threejs.org), which is also MIT ([its license](studio/static/three.LICENSE.txt)).
