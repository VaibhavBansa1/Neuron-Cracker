# The pages

Open a model at the top first. **Unload** next to it takes the model out of graphics memory; the file stays. After that, a refresh does not load a model by itself. **Restart** starts the studio again with the newest code and refreshes the page with the same model; the text clears, saved runs stay. On a wide screen, Change and Runs are part of the Play page. On a phone they are pages of their own.

## Play
Write text, press Run, and see each new word with its chance.
- Drag the red handle to pull the text back, then continue or ask something else.
- Click a word to see what else the model considered. Click one of those to force it.
- The 3D view shows one word at a time: the word you clicked. A dot is a neuron, a line is a push on a neuron in the next layer.
- Dots: orange is a positive value, blue a negative one, and dark is close to zero. Blue does not mean "off".
- Lines: orange pushes the next neuron's gate open, blue pushes it shut. Only the 8 strongest between two layers are drawn.
- "Run 5 times" with the randomness frozen shows that a difference comes from your change, not from luck. Unfreeze it to see how much the answers vary.
- Under the 3D view, tap a layer number or drag over several, then use the slider to move those layers apart. With none chosen, it moves all of them. Tap a chosen layer again, or press "Show all layers", to let go.

**Panels (wide screen).** Play has five: Controls, 3D view, Text, Runs, Inspector.
- **Close:** the ✕ on a panel. Open it again with the buttons at the top right.
- **Move:** drag a panel by its name. Drop it above, below, or at the side of another one.
- **Resize:** drag the gap between two panels.
- **Enlarge:** the □ button, or double-click the name.
- **Reset** puts everything back. The browser remembers your layout.

On a phone the order is fixed, and only the 3D view can be closed.

## Change (the Controls panel on Play)
- **Freeze:** keep the text or the randomness fixed, so only your change makes a difference.
- **Fewer bits:** store the weights more roughly.
- **Swap activation functions**, **flip bits**, **find fragile bits**.

## Steer
Push the model's inner numbers in a direction while it writes. The file does not change.

| Control | Meaning |
|---|---|
| Orange dot | Which way to push, and how hard. Too far breaks the text |
| Across, Up | Which two directions are on the map |
| Layer bars | Which layers get the push. A taller bar means the model tells the two ends apart more clearly there |
| Original, Steered | The answer without and with the push |
| Show 9 directions | The same start: 8 pushes, with the original in the middle |
| Make your own direction | Two groups of example lines. Their difference becomes the direction |

## Learn
Follow one word through the whole model, step by step, with its real numbers.

## Memory
What the model has in front of it, and the notes it keeps (the KV cache).
1. **Context window:** how full it is.
2. **KV cache:** a map with one row per layer and one column per token. "Write the next word" adds one column. The count shows how many tokens were reused and how many were worked out.
3. **Go back:** return to an earlier word and add something else. Only the new part is worked out.
4. **Break the memory:** hide words, or store the notes with fewer bits. It compares three answers: good memory, damaged memory, and the words never being there.
5. **Race:** the same 16 words with and without the cache.
6. **Cost:** how much memory the notes need.

Good first test: keep the example text and hide "Bruno". Most models then guess another dog name. Then try 4 bits, and 2 bits.

This page always uses the original model. Changes from other pages do not apply here.

## Prompts
Give two groups of prompts. It finds the neurons that light up for one group and not the other, and can switch them off.

## Models
Compare the design and the bits of two files, even ones the studio cannot run.
