# How it works, and its limits

## What works on what
| Feature | Any GGUF | Models that can run |
|---|---|---|
| Layers, tensors, settings | Yes | Yes |
| Compare two models: design, layers, bit patterns | Yes | Yes |
| Everything else: run, rewind, steer, flip bits, 3D view, Learn, Memory, Prompts | | Yes |

## How freezing works
- Frozen randomness: the random number for each word depends only on the seed and the word's position. Pull the text back and continue, and you get the same words, unless you changed something.
- Your changes never touch the file. They live in memory. "Save as a new GGUF" writes a separate copy.

## Limits to remember
- Prompt comparison uses how strongly each neuron lights up (positive or negative), averaged over the words of a prompt without the first. Neurons may respond to the wording as well as the topic.
- Model comparison looks at overall bit patterns. Separately trained models have no matching bits.
- Steering uses the difference between two groups of example lines. 1 on the map is half the distance between the groups, shared over the chosen layers. Far from the middle the text falls apart, sooner in small models.
- "Fewer bits" rounds the weights again inside the engine, one scale per 32 weights. It is close to, but not the same as, the Q4 formats other programs use.
- The lines in the 3D view are direct paths between the strongest neurons of neighbouring layers. They ignore attention and normalisation. Really, every later layer can read what a neuron wrote.
- A 4-bit file is smaller, but it does not run faster here. Every file is unpacked to 16 bits, so that you can change its weights.
- "Damage" is how far the predictions moved on your current text only (KL divergence). Another text can rank bits differently.
- "Flip a risky bit" and the scan target the shared scale of a Q8_0 block. In other formats they fall back to any bit.
