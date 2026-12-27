# Overview

Read this first. It is enough to understand the project without any earlier conversation.

## What it is
Neuron Cracker is a small website that runs on your own PC. It opens an AI model file (GGUF), runs it, and shows what happens inside. You can also change things inside while it runs, and see what breaks.

It is a learning tool. The goal is a **visual understanding** of how language models work, not a fast chat app.

## Why it exists
1. See how a model turns text into the next word.
2. Change one thing at a time and watch the effect.
3. Understand how people change a model's behaviour, including "uncensoring": steering, abliteration, and LoRA or fine-tuning. See [CONCEPTS.md](CONCEPTS.md).

## How to start it
Double-click `start.bat`. The site opens at http://127.0.0.1:8770. Close the black window to stop it. After a change to a `.py` file, press **Restart** at the top of the page. If the page does not answer, double-click `start.bat` again, type R and press Enter. That also works when the black window is gone. Changes to the page itself only need a refresh.

## Where it stands (28 December 2026)
| Page | State |
|---|---|
| Play, Change, Runs | Working. Layers in the 3D view can be pulled apart since 28 December 2026 |
| Steer | Working |
| Learn | Working |
| Memory | Added on 26 December 2026. Tested on SmolLM2, Qwen3, Qwen2.5, Gemma 3 and Gemma 4 |
| Prompts, Models | Working |
| Refusal | Idea only, not built |
| LoRA | Idea only, not built |

## Ideas for later
These were discussed. None is decided or started.
1. **Refusal page:** find the refusal direction, show in which layers it is clear, and compare answers before and after it is removed. The Steer page already has most of the parts.
2. **LoRA page:** show the small trained matrices next to the frozen weights.
3. **Side by side:** steering, abliteration and LoRA on the same prompts, with a check for lost quality.

## The other documents
- [PAGES.md](PAGES.md): each page and what to try.
- [CONCEPTS.md](CONCEPTS.md): the ideas in plain words.
- [FINDINGS.md](FINDINGS.md): what our own tests showed.
- [CODE.md](CODE.md): how the code is organised.
