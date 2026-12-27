# The ideas in plain words

## How a model writes
1. The text is cut into **tokens**: words or parts of words.
2. Each token becomes a long **list of numbers**.
3. The list goes through the **layers**, one after another. Each layer reads it and changes it a little.
4. After the last layer, the list decides the chance of every possible next token.
5. One token is picked, and it starts again for the next one.

Picture a line of workers who pass a note along. The layers are the workers. The list is the note.

## Where the neurons come from
A GGUF file has no list called "neurons", and that confuses people. This is what is in it:

| Thing | In the file? |
|---|---|
| Weights | Yes. They are most of the file |
| The model's type, such as `qwen3` | Yes |
| Neurons | Not by name. Neuron 5 of a layer is number 5 in three of its tables: `ffn_gate`, `ffn_up` and `ffn_down` |
| Activation function | No. It is only a formula. The type tells our code which one to use (`studio/arch.py`) |
| How strongly a neuron is active | No. It is worked out while the model runs |

For each word, the value of a neuron is `activation(gate) × up`. Qwen3 0.6B has 28 layers with 3,072 neurons each, so 86,016 in all.

Think of a recipe book. It lists the amounts and the name of the dish. The taste exists only once you cook.

## Direction
A direction is also a list of numbers. It says which numbers go up and which go down.

    average list for happy sentences
    - average list for sad sentences
    = the "happy" direction

"Happy" is not one neuron. It is a pattern spread over many numbers, and it can be mixed with other things, such as tone or topic.

## Steering
Add part of a direction to the list, in some layers, for every new token. No neuron is switched off, and the file does not change. More varied examples usually give a direction that works on more prompts, but this is never certain.

## Three ways people "uncensor" a model
| Way | What changes | Training | Lasts |
|---|---|---|---|
| Steering | The list, while it runs | No | Only while it is on |
| Abliteration | The weights: they can no longer write along the refusal direction | Usually no | Yes, in the new file |
| LoRA, fine-tuning | New small matrices (LoRA) or the weights themselves | Yes | Yes |

The **refusal direction** is found like any other: the average over prompts the model refuses, minus the average over prompts it answers. Removing refusal adds no knowledge, and it can lower quality. Always test on prompts that were not used to find the direction.

## Same question, different answer
With the randomness off, a model should always write the same. Online services often do not.

[Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) asked one model the same question 1,000 times. The first 102 tokens were the same in every answer. At token 103 some went another way, and in the end there were 80 different answers. That place belongs to that question and that model. It is not a fixed number.

The cause they found: a server works on many people's questions together, and the size of that group changes. This changes tiny roundings, and now and then a word. The studio runs one text at a time, so this does not happen here. See [FINDINGS.md](FINDINGS.md).

## Context window
The most text the model can have in front of it at once. Messages, answers and hidden instructions all count. Between two turns of a chat, the model itself remembers nothing: the earlier text is given to it again.

## KV cache
For every token, each layer keeps two notes:
- **Key:** the label on a drawer.
- **Value:** what is inside.

A new token asks a question, compares it with all the labels, and takes from the drawers that fit. That is **attention**. Old notes never change, so they are kept instead of being worked out again. The answer is the same, only faster. The price is graphics memory, which grows with every token.

**Going back** to an earlier point keeps the notes up to there. Only the new text has to be worked out.

**Hiding a word is not the same as deleting it.** Later words have already read it, and kept some of it in their own notes. The Memory page shows both.

**Fewer bits:** in our tests with one short text, 8 bits did not change the first word in any of five models. At 4 bits, some changed. At 2 bits, all fell apart.
