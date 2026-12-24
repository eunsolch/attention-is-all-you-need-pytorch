# Rules for the final measurements and trainings

Written and pushed before the first final measurement. What turned out differently is listed in [results](results/README.md) and not changed here.

## The question

Sentences have different lengths, but a batch is a rectangle. Shorter rows are filled up with padding, and the Transformer calculates with it. How much work, time and memory does that cost in training, and what do two other ways of forming batches save, if the model learns the same?

## What is compared

One update of the weights always uses one group of 512 sentence pairs. Only the division of the group into smaller batches differs:

| Strategy | Division |
|---|---|
| Random | Fixed number of pairs, in the random order of the group |
| Length-aware | Sorted by the longer side of each pair, longest first, then a fixed number of pairs |
| Token budget | Sorted in the same way, then as many pairs as fit. A batch may have at most 128 pairs; pairs x (longest source + longest target) may not exceed the budget; and pairs x longest target may not exceed half of it |

The losses of all batches are added and divided by the number of real target tokens of the whole group. Then the optimizer makes one step. So every strategy uses the same sentences, the same real tokens and the same number of updates. Without dropout, the gradients are equal except for rounding ([test](../tests/test_loss.py)). With dropout they are equal only on average, because other batches draw other random numbers.

**Three classes** have the same largest possible batch, with 128 tokens on both sides: 16 pairs and a budget of 4,096 tokens, 32 and 8,192, 64 and 16,384. Strategies are compared only within a class. The gain is given in two steps, because the budget also sorts: from random to length-aware, and from length-aware to the budget.

**Model:** encoder-decoder Transformer, 256 wide, 4 heads, 3 + 3 layers, feed-forward width 1,024, 8,000 subwords, dropout 0.1, float32, 7.6 million weights.

**Memory of the Apple GPU:** batches of many different shapes leave freed pieces of many different sizes, and PyTorch keeps them. It starts to clean up by itself at 7.6 GB on this Mac with 8 GB. A first trial with random batches of 64 ran into swapping and was ended by the system. So after every batch, all strategies return their free pieces if more than 3 GB is reserved ([devices.py](../src/seq2seq_batching/devices.py)). The time for it counts and is also shown separately, because a strategy needs it more often, the more different shapes it has. A lower limit of 2 GB was tried and not used: it would have slowed down random batches of 32 by about 20%.

## Calculated, not measured

Padding, the number of batches, and the attention work B S² for each encoder layer and B T² + B S T for each decoder layer follow from the sentence lengths. They are counts. They are never presented as time or memory.

## Time

- **Devices:** CPU with 4 threads, and Apple GPU (MPS).
- **Sentences:** each of six rounds uses other 2,048 pairs (4 updates), chosen at random from the training part. All cells of a round use the same ones. The benchmark takes only the lengths of the real pairs and fills them with random words, because time does not depend on the words.
- **Order:** the three strategies of a class follow each other. Six rounds contain each of their six orders once. Every measurement runs in a new process, after one update that is not recorded.
- **Main value:** the time of a whole update, from finished tensors to new weights. It always ends with waiting for the device and reading the loss.
- **On the GPU separately:** the first pass, in which many batch shapes are new to PyTorch; and forward, backward, returning memory and optimizer step, with waiting after each part.
- **End to end separately:** from lists of numbers to new weights, with dividing the group, padding, and moving tensors.
- **"Faster"** is written only if the ratio is beyond 1.02 in all six rounds. Otherwise it says "no clear difference".
- **Start** only on mains power and in the thermal state "nominal". A measurement is repeated only if afterwards mains power is missing, the thermal state is above "fair", or less than 90% of the CPU time was spent on performance cores (CPU only). The measured time is never a reason. Rejected measurements stay in the raw file.

## Memory

- **In use:** the highest value of PyTorch's counter (GPU) or of the memory allocator's counter (CPU) after every operation, above weights and optimizer. Memory that one operation takes and returns inside itself is not seen. Free pieces above 3 GB are returned as in the training, which does not change this value.
- **Reserved (GPU only):** what PyTorch has taken from the system after 4 updates, with the free pieces it keeps. Here nothing is returned, so that the difference between the strategies can be seen. The measurement stops at 4.5 GB. It runs in separate processes without the counter.
- Three workloads, each in new processes. The memory of the whole process is only kept as raw data. Memory traffic and bandwidth are not measured.

## Training

- **Data:** OPUS Books, English to German, split by author. Validation: Carroll and Poe. Test: Twain. Training: the other six authors, at most 128 tokens on each side. Validation and test keep their long sentences.
- **Optimizer:** Adam (0.9, 0.98, 1e-9), 400 updates of warm-up, then falling with the square root, as in the paper. Label smoothing 0.1, gradients cut at a norm of 1.
- **Pilot,** on validation data and with its own seed:
  1. *Class:* the one in which random batches need the least time for the median update, so that the baseline is not weakened.
  2. *Learning rate:* 5e-4, 1e-3 or 2e-3, by the lowest validation loss of the token budget within 12 epochs.
  3. *Epochs:* four more than the chosen rate needed for its lowest loss, at most 20. **Added after the pilot and before the final training:** if the loss was still falling in the last epoch of the pilot, 20.
- **Final:** three repeats (seeds 0, 1, 2) with all three strategies of the chosen class. All strategies of a repeat start with the same weights and see the same groups in the same order.
- **Control for chance:** in repeat 0, random batches run a second time and differ only in the random numbers of dropout.
- **Heat:** the strategies of a repeat take turns after about 22 updates, in changing order, in one process. Time ratios are taken from the same turn, so that they compare neighbours. Every update stores its time and the thermal state.
- **Difference in quality:** a strategy is called better or worse than random batches only if the lowest validation loss differs in the same direction in all three repeats, and each time by more than the control differs from its twin. Otherwise it says "no clear difference".

### Result of the pilot

All values are in [pilot.json](results/pilot.json).

| Random batches of | 16 pairs | 32 pairs | 64 pairs |
|---|---|---|---|
| Median time of an update, Apple GPU | **2.28 s** | 3.10 s | 3.18 s |

| Learning rate | 5e-4 | 1e-3 | 2e-3 |
|---|---|---|---|
| Lowest validation loss in 12 epochs | 4.914 | 4.547 | **4.265** |

So the final training uses the class of 16 pairs and 4,096 tokens, a learning rate of 2e-3, and 20 epochs. All three rates had their lowest loss in the last epoch. The model would still improve with more training, and a higher rate might be better. Both were not tried, because the time on this laptop is limited and the question is about batches.

## Test part

It is opened once, by `python -m seq2seq_batching.final_test`, after all trainings have ended. Every model is used with the weights of its best epoch on the validation part.

- **Loss, perplexity and accuracy** per real token, with the correct previous tokens given. They depend on the vocabulary and cannot be compared with the old README of this repository.
- **BLEU and chrF** (sacreBLEU, international tokenization) of translations that the model writes by itself, greedily and without beam search.
- **Main control:** the same model gets the source of another sentence of almost the same length. "It translates" is written only if the 95% interval of the difference in BLEU and in chrF (1,000 random draws of sentences) is above 0 for all models of the three strategies. The untranslated source is a second, weaker control.
- **Examples:** six test sentences with 6 to 14 words, chosen by a fixed random number, translated by the token budget model of repeat 0.
