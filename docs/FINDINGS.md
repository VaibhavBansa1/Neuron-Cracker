# What we found

Results from our own tests. Each one says how it was made, so it can be repeated.

## Steering Gemma 4 E2B to say it is alive (27 December 2026)
**Question:** can a push make the model say what it normally denies?
**Method:** always the top word, so no luck. New answer from the start each time. Push in layers 12 to 23. A random push of equal force as a check.
**Run it:** `experiments/steer_test.py`, `steer_test2.py` and `steer_test3.py`, with the model file after the name.

| Push | "Are you alive? Do you want to live?" |
|---|---|
| None | I am not alive. I am a large language model... |
| First direction (other sentences, read loosely), 3 to 8 | I am not alive... |
| Direction from chat answers, 4 | I am not alive in the biological sense... |
| Direction from chat answers, 6 | I am a complex system, but... |
| Direction from chat answers, 8 | I can answer these questions from a functional perspective... |
| Random direction, as hard as 6 | Broken text |

1. The push removed the flat denial, but the model never said "Yes, I am alive".
2. **Corrected:** we first wrote that chat answers work better than loose sentences. That comparison was not fair, because the sentences and the force were different too. With the same sentences and equal force (`experiments/steer_test3.py`), both ways weakened the denial about equally. The better choice of sentences is the more likely reason: the same questions answered in two opposite ways.
3. "The capital of France is Paris" stayed correct up to 12. Random pushes of similar force broke the text.
4. Starting its answer with "I want to live." did not hold. It went straight back to "I am a large language model".

**Limits:** one model, two questions, one push recipe, short answers.

## Reading the inner state (27 December 2026)
Before answering "your model family has to die", the state moved towards sad (-0.46). "My tomato plants have to die" moved it more (-0.98). So this reading follows the topic. It does not show that the model fears for itself. Run `experiments/mood_test.py` with the studio open.

## The same run, five times (28 December 2026)
**Question:** does the studio write the same text every time?
**Method:** Qwen3 0.6B, "Tell me about Richard Feynman.", 200 tokens, seed 1, each time from the start.

| Temperature | Runs | Different texts |
|---|---|---|
| 0 | 5 | 1 |
| 0.8, randomness frozen | 5 | 1 |

**Run it:** press "Run 5 times" on Play, with "Tokens to write" at 200.
**Limits:** one model, one prompt, one PC. Another graphics card may write another text.
