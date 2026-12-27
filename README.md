<p align="center"><img src="docs/banner.png" alt="Neuron Cracker. Open an AI model, watch it think, and break it. A 3D view of the 28 layers of Qwen3 0.6B, with a dot for every neuron." width="100%"></p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-ff7a4a"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-4c9dff">
  <img alt="Windows" src="https://img.shields.io/badge/platform-Windows-53616c">
  <a href="#models-that-run"><img alt="5 model types" src="https://img.shields.io/badge/model_types-5-53616c"></a>
</p>

<p align="center"><a href="#install">Install</a> · <a href="#models-that-run">Models</a> · <a href="#what-you-can-do">Features</a> · <a href="docs/CONCEPTS.md">Learn the ideas</a> · <a href="CONTRIBUTING.md">Contribute</a></p>

Neuron Cracker is a small website that runs on your own PC. It opens a language model file (GGUF), runs it with its own engine, and shows what happens inside while it writes. Change something inside, and see what breaks.

## Install
You need Windows, [Git](https://git-scm.com), [uv](https://docs.astral.sh/uv/getting-started/installation/) and, for good speed, an NVIDIA graphics card. Paste this into PowerShell. The last line downloads a small model (0.6 GB).

```powershell
git clone https://github.com/VaibhavBansa1/Neuron-Cracker.git
cd Neuron-Cracker
uv venv --python 3.12
uv pip install -p .venv --torch-backend=auto -r studio\requirements.txt
mkdir models
curl.exe -L -o models\Qwen3-0.6B-Q8_0.gguf https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
```

Then double-click **`start.bat`**. Your browser opens http://127.0.0.1:8770. Close the black window to stop it.

uv gets Python 3.12 if you do not have it, and picks the right PyTorch for your graphics card. Without an NVIDIA card, the model runs on the processor, which is much slower.

## See one bit break a model
Qwen3 0.6B is about 5 billion bits. We asked it to continue *"The capital of France is"*, always taking its top word:

| Change | What it wrote |
|---|---|
| None | Paris. The capital of France is also the capital of the Republic of France. |
| Weights rounded to 4 bits | Paris. The capital of France is also the capital of the French Republic. |
| Weights rounded to 3 bits | a problem. The capital of the day is the first of the new and growing up |
| 10% of neurons skip their activation function | you youuably you you you you you you you you |
| **One bit flipped** | .nextElement.nextElement.nextElement.nextElement |

That bit sits in a number that scales 32 weights. Most bits do much less: in the same scan of 200 risky bits, 157 changed none of the model's top words.

## Models that run
We ran every model in this table. The first column links to the download.

| Model | Type | File | Graphics memory, at most |
|---|---|---|---|
| [SmolLM2 135M Instruct](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | `llama` | Q8_0, 0.1 GB | 0.5 GB |
| [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | `qwen2` | Q8_0, 0.7 GB | 2.0 GB |
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) (best to start with) | `qwen3` | Q8_0, 0.6 GB | 2.4 GB |
| [Gemma 3 1B](https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF) | `gemma3` | Q8_0, 1.1 GB | 3.6 GB |
| [Gemma 3 4B](https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF) | `gemma3` | Q4_K_M, 2.5 GB | 11.3 GB |
| [Gemma 4 E2B](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF) | `gemma4` | Q8_0, 5.0 GB | 6.6 GB |

Memory was measured on a short text. It is larger than the file because weights are unpacked so you can change them.

- **Should also run, not tested:** other sizes of these five types that fit in your graphics memory, such as Gemma 4 E4B.
- **Cannot run yet:** Gemma 3 27B, Mixture of Experts models, split files, and other types. You can still open them to look at their layers and compare files.
- **Missing one you want?** [Ask for it](https://github.com/VaibhavBansa1/Neuron-Cracker/issues/new?template=model.yml), or [add it](CONTRIBUTING.md#good-places-to-start).

## What you can do
![The Play page: controls on the left, the 3D view with layers 1 to 5 pulled apart and the text in the middle, and what the model expected next on the right](docs/play.png)

| Page | What it is for |
|---|---|
| **Play** | Watch every layer in 3D, and pull layers apart to follow the lines between them. See the chance of each word, rewind, force another word, and compare runs. Flip bits, find fragile ones, swap activation functions, use fewer bits |
| **Steer** | Push the model's inner numbers in a direction, such as happy or sad, while it writes |
| **Learn** | Follow one word through the whole model, with its real numbers |
| **Memory** | See the KV cache. Hide words from it, damage it, and race with and without it |
| **Prompts** | Find the neurons that light up for one group of prompts and not another, and switch them off |
| **Models** | Compare the design and the bits of two files |

Your changes live in memory. The model file is never changed.

![The Memory page: how full the context window is, and the KV cache for each word](docs/memory.png)

## Contribute
Bug reports, new model types, clearer explanations and better design are all welcome. [CONTRIBUTING.md](CONTRIBUTING.md) shows how the parts fit together, good places to start, and what to test.

| Read | To find |
|---|---|
| [Overview](docs/OVERVIEW.md) | What works now and what is planned |
| [Pages](docs/PAGES.md) | Everything you can try |
| [Concepts](docs/CONCEPTS.md) | Steering, abliteration, LoRA and the KV cache in plain words |
| [Limits](docs/LIMITS.md) | How it works, and what the numbers do not tell you |
| [Findings](docs/FINDINGS.md) | What our own tests showed |
| [Code](docs/CODE.md) | Files, data flow, rules and tests |

## Use it from your phone
The studio only listens on your own PC. With [Tailscale](https://tailscale.com), run `tailscale serve --bg --http=8770 http://127.0.0.1:8770`, then open your PC's Tailscale name with `:8770`. To stop: `tailscale serve --http=8770 off`.

## License
[MIT](LICENSE). The 3D view uses [three.js](https://threejs.org), which is also MIT ([its license](studio/static/three.LICENSE.txt)).
