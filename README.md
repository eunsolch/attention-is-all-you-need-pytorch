# Efficient Transformer Training with Length-Aware Batching and Dynamic Token Budgets

[![CI](https://github.com/eunsolch/attention-is-all-you-need-pytorch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eunsolch/attention-is-all-you-need-pytorch/actions/workflows/ci.yml?query=branch%3Amain)

Sentences have different lengths, but a batch is a rectangle. Shorter sentences are filled up with padding, and a Transformer calculates with it as if it were text. This project trains the same small translation model with three ways of forming batches. **How much work, time and memory does padding cost, what do sorted batches and token budgets save, and does the model still learn the same?** Measured on an Apple M2 laptop with 8 GB of memory, on its CPU and its GPU.

This is an independent portfolio project for learning and engineering. It is not a product, not research, and not maintained continuously. The architecture is that of "Attention Is All You Need" (Vaswani et al., 2017), in a much smaller size. The paper's translation results were not reproduced.

![One update with 512 sentence pairs as rows, divided by three strategies. With random batches, grey padding covers most of the area. With length-aware batches and a token budget, it is a narrow edge.](docs/results/batches.png)

## Results at a glance

**The same 20 epochs of training took 66 to 67 minutes of updates with random batches, 34 with sorted batches, and 29 with a token budget** (Apple GPU, the smallest of three sizes). The validation loss was not worse in any of three repeats. Most of the gain comes from sorting. No strategy lowers the peak of memory by much.

Time of one update with the same 512 sentence pairs, from finished batches to new weights, and the highest memory in use:

<!-- overview -->
| Device | Class | Random | Length-aware | Token budget | Length-aware against random | Memory, random | Memory, budget |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPU | 16 pairs / 4,096 tokens | 4,458 ms | 2,067 ms | 1,984 ms | **2.2 times as fast** | 522 MB | 513 MB |
| CPU | 32 pairs / 8,192 tokens | 5,566 ms | 2,063 ms | 2,295 ms | **2.6 times as fast** | 1,014 MB | 1,011 MB |
| CPU | 64 pairs / 16,384 tokens | 6,323 ms | 2,439 ms | 2,703 ms | **2.6 times as fast** | 1,980 MB | 2,044 MB |
| Apple GPU | 16 pairs / 4,096 tokens | 2,174 ms | 845 ms | 847 ms | **2.1 times as fast** | 499 MB | 486 MB |
| Apple GPU | 32 pairs / 8,192 tokens | 2,477 ms | 941 ms | 981 ms | **2.6 times as fast** | 941 MB | 924 MB |
| Apple GPU | 64 pairs / 16,384 tokens | 2,581 ms | 1,032 ms | 1,099 ms | **2.5 times as fast** | 1,818 MB | 1,855 MB |
<!-- end -->

Times are medians of 24 updates. Ratios are medians of six rounds, each with the same sentences for all strategies. On the GPU with 16 pairs the two do not match (2.6 and 2.1), because some updates also had to return free memory ([details](docs/results/README.md#returned-memory)).

- **Padding is the waste.** It fills 62% to 70% of the random batches, but only 13% to 27% of the sorted ones.
- **Sorting is the big step.** One update is 2.1 to 2.6 times as fast, in every class and on both devices.
- **The token budget is a small step, and not always forward.** In the training it was 1.15 times as fast as sorting alone. On the CPU it was about 10% slower in the two larger classes.
- **Quality is about the same, and modest.** The models translate, but weakly (BLEU below 4). They are small and have seen only 44,133 sentence pairs. One of the scores is slightly lower without random batches ([details](#translation)).

The tables are generated from the [raw results](docs/results), and [tests](tests/test_results.py) recompute them and the main numbers in this text.

## The idea

```mermaid
flowchart LR
    group["512 sentence pairs<br/>of one update"] --> divide{"Strategy"}
    divide --> b1["Batch 1"] & b2["Batch 2"] & b3["..."]
    b1 & b2 & b3 --> model
    subgraph model["Encoder-decoder Transformer"]
        direction LR
        source["English"] --> encoder["3 encoder layers<br/>self-attention"]
        target["German so far"] --> decoder["3 decoder layers<br/>masked self-attention"]
        encoder -- "cross-attention" --> decoder
        decoder --> logits["Next token"]
    end
    model --> sum["Sum of all losses<br/>/ all real tokens"] --> step["One optimizer step"]
```

| Strategy | How the 512 pairs are divided |
|---|---|
| **Random** (baseline) | Fixed number of pairs, in random order |
| **Length-aware** | Sorted by the longer side of each pair, then a fixed number of pairs |
| **Token budget** | Sorted in the same way, then as many pairs as fit, but at most 128: pairs x (longest source + longest target) may not exceed the budget, and target tokens may fill at most half of it |

**All three do the same work.** Every update uses the same pairs, whatever the strategy. The losses of all batches are added and divided by the number of real target tokens, and then the optimizer makes one step. So no strategy can look faster because it drops long sentences or makes fewer updates.

**The comparison is fair in memory, too.** Strategies are compared in classes with the same largest possible batch: 16 pairs with 128 + 128 tokens are 4,096 places, and that is also the budget.

## What padding wastes

Calculated from the lengths of all 44,133 training pairs, not measured:

<!-- padding -->
| Class | Strategy | Padding | Batches per epoch | Pairs per batch | Largest batch, places | Attention work per pair, thousands | Against random |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 pairs / 4,096 tokens | Random | 61.8% | 2,759 | 16 | 4,080 | 62.9 | 100% |
| 16 pairs / 4,096 tokens | Length-aware | 12.6% | 2,759 | 16 | 4,096 | 17.4 | 28% |
| 16 pairs / 4,096 tokens | Token budget | 19.2% | 888 | 50 | 4,096 | 19.0 | 30% |
| 32 pairs / 8,192 tokens | Random | 66.5% | 1,380 | 32 | 8,160 | 80.0 | 100% |
| 32 pairs / 8,192 tokens | Length-aware | 17.6% | 1,380 | 32 | 8,192 | 20.1 | 25% |
| 32 pairs / 8,192 tokens | Token budget | 25.8% | 549 | 80 | 8,192 | 22.8 | 29% |
| 64 pairs / 16,384 tokens | Random | 69.7% | 690 | 64 | 16,384 | 96.3 | 100% |
| 64 pairs / 16,384 tokens | Length-aware | 26.7% | 690 | 64 | 16,384 | 26.3 | 27% |
| 64 pairs / 16,384 tokens | Token budget | 32.6% | 432 | 102 | 16,384 | 29.3 | 30% |
<!-- end -->

Means of five epochs. "Attention work" counts how often a query is compared with a key: pairs x length² in every encoder layer, and pairs x (target² + target x source) in every decoder layer.

**Random batches are mostly padding:** 62% to 70% of everything the model calculates with. Sorting brings that down to 13% to 27%. The token budget needs a little more, 19% to 33%, because its batches of short sentences are larger and hold more different lengths. In exchange it needs fewer batches, 888 instead of 2,759 per epoch in the smallest class. In the largest class, more than half of its batches end at the limit of 128 pairs and not at the budget.

- **Equal tokens are not equal work.** 16 long pairs with 128 + 128 tokens and 128 short pairs with 16 + 16 fill the same 4,096 places. The long ones need eight times as many attention comparisons.
- **A token budget limits memory, not attention.** The attention work of a batch stays limited only because no training sequence has more than 128 tokens. An additional [limit for attention](docs/results/README.md#a-limit-for-attention-work) is built in and was calculated.
- **More pairs to sort from mean less padding.** With 2,048 instead of 512 pairs, padding would fall from 18% to 11% in the class of 32. But then the optimizer makes fewer steps ([table](docs/results/README.md#more-pairs-to-sort-from)).

## Does the model still learn the same?

**Without dropout, the gradients are the same.** The relative difference between the strategies is below 1e-12 in float64 and 1e-4 in float32. These limits were [fixed before the first comparison](src/seq2seq_batching/numerics.py), and [tests](tests/test_loss.py) check them on every push. This holds for one update from the same weights.

- **The normalization is what makes it right.** If each batch were averaged and then the batches, short sentences would count too much. With [made-up lengths](docs/audit.md#the-loss-matters-more-once-batches-are-sorted), the gradient would be wrong by 14% with random and by 72% with sorted batches.
- **Whole trainings are not identical.** Dropout draws other random numbers when the batches are different, and small rounding differences grow. So the trainings below are compared with a control that shows how much pure chance changes.
- **The model itself was checked against PyTorch's `nn.Transformer`** with the same weights: every layer, the attention weights, the loss of each token and the gradients ([tests](tests/test_model.py)).

## Time

![Four bar charts: time of one update and highest memory in use, on the CPU and on the Apple GPU, in three classes. Random batches take more than twice as long as the other two strategies. The memory bars of one class are almost equally high.](docs/results/benchmark.png)

**Sorting is the big step, the budget a small one.** With length-aware batches, the same 512 pairs take less than half the time in every class, on both devices. Going from there to a token budget is slower in two classes on the CPU (by about 10%), and in the other four there is no clear difference. This is the time from finished batches to new weights. Forming the batches and moving them to the GPU comes on top. That makes the gain of sorting on the GPU smaller, 2.0 to 2.4 times instead of 2.1 to 2.6 ([end to end](docs/results/README.md#end-to-end)). And it is where the budget can win.

**Time follows the places, not the attention work.** A place is one position in a batch, with a token or with padding:

<!-- follows -->
| Class | Step | Ratio of places, calculated | Ratio of attention work, calculated | Ratio of times on the CPU, measured | Ratio of times on the Apple GPU, measured |
| --- | --- | --- | --- | --- | --- |
| 16 pairs / 4,096 tokens | Random to length-aware | 2.28 | 3.58 | 2.15 | 2.11 |
| 16 pairs / 4,096 tokens | Length-aware to token budget | 0.93 | 0.92 | 1.05 | 1.20 |
| 32 pairs / 8,192 tokens | Random to length-aware | 2.45 | 3.93 | 2.64 | 2.58 |
| 32 pairs / 8,192 tokens | Length-aware to token budget | 0.90 | 0.89 | 0.91 | 0.93 |
| 64 pairs / 16,384 tokens | Random to length-aware | 2.41 | 3.62 | 2.55 | 2.47 |
| 64 pairs / 16,384 tokens | Length-aware to token budget | 0.92 | 0.90 | 0.91 | 0.94 |
<!-- end -->

How many times less the second strategy has or needs. Below 1, it has or needs more. **The 1.20 is not a gain of the budget:** in four of six rounds, one update with sorted batches had to return free memory and took about twice as long. Without these updates, the ratio is about 1.0 ([details](docs/results/README.md#returned-memory)).

- **Attention grows with the square of the length, but here it is not what costs most.** From random to sorted batches, the time ratios are close to the ratio of the places and far from that of the attention work. A likely reason can be calculated: for one target place, the output layer multiplies 256 x 8,000 = 2.0 million numbers and one feed-forward layer 0.5 million. Comparing the place with 128 others and collecting the result takes 2 x 128 x 256 = 0.07 million. With much longer sequences this would change.
- **The budget has 8% to 11% more places** than sorted batches. On the CPU, it needs about that much more time in the two larger classes.
- **Fewer batches help on the GPU when batches are small.** In the smallest class, the budget needs 10 batches per update instead of 32. End to end, with padding and moving the data to the GPU, it is 1.14 times as fast there, and 1.07 times in the middle class. In the largest class it is slower ([all ratios](docs/results/README.md#end-to-end)).
- **New shapes cost little.** Up to 98% of the batches have a shape that the GPU has not seen before in that process, and the first pass takes at most 2% longer.

## Memory

**Better batches hardly change the peak.** In each class, all three strategies need almost the same memory at the highest point. Their medians differ by at most 8%, because each of them has one batch of the longest sentences, and it is almost equally large. This is what makes the comparison of the times fair.

- **What lowers the peak is a smaller class,** and with sorted batches that costs no time. Batches of 16 need about a quarter of the memory of batches of 64, and one update is still not slower.
- **Target tokens need the most.** The peak grows almost exactly with the number of target places. For each of them, the model calculates 8,000 scores, and their gradients are needed, too. That is why the token budget has a limit of its own for the target.
- **On the GPU, PyTorch reserves much more than is in use.** Batches of many different shapes leave free pieces of many different sizes. If nothing is returned, random batches of 64, and in one of three workloads also the token budget, grow beyond 4.5 GB within four updates, although at most 1.8 GB are in use ([table](docs/results/README.md#memory)). On this Mac with 8 GB, that ended a first trial. So the [training returns free memory](src/seq2seq_batching/devices.py) above 3 GB.

These are the counters of PyTorch and of the memory allocator, read after every operation. They are not the physical memory of the computer.

## Training

Three repeats in the class of 16 pairs / 4,096 tokens, 20 epochs each, on the Apple GPU. In each repeat, all strategies start with the same weights, see the same groups of pairs, and take turns after about 22 updates, so that heat meets them alike.

![Validation loss of all runs. After the same number of updates, the curves lie on top of each other. After the same time, the curves of sorted batches and token budget are far ahead of random batches.](docs/results/training.png)

<!-- trained -->
| Batches | Time of all updates | Lowest validation loss | BLEU on the test part |
| --- | --- | --- | --- |
| Random | 67, 67, 66 min | 4.046, 4.071, 4.057 | 3.83, 3.87, 3.79 |
| Length-aware | 34, 34, 34 min | 4.028, 4.042, 3.993 | 3.77, 3.81, 3.88 |
| Token budget | 29, 29, 29 min | 4.040, 4.041, 4.049 | 3.84, 3.95, 3.83 |
<!-- end -->

- **The same loss in about half the time or less.** Length-aware batches were 1.97 times as fast as random ones, and the token budget 2.27 times. In every repeat, both reached the lowest loss of random batches, after 26 to 34 minutes of updates instead of 66 or 67.
- **Here the token budget pays off.** It was 1.15 times as fast as sorting alone, and faster in every one of 240 turns. That agrees with the 1.14 measured end to end. A likely reason: padding one batch and moving it to the GPU takes about 6 ms (calculated from the two sorted strategies), and the budget needs 22 batches fewer per update.
- **The validation loss was not worse. Better is not proven.** Both strategies ended with a lower loss than random batches in all three repeats, by 0.006 to 0.065. By the [rule fixed beforehand](docs/protocol.md#training), that counts as "better", because two runs that differ only in dropout ended just 0.0005 apart. But that was luck: in their last ten epochs, the same two runs were up to 0.031 apart, and only one of the six differences is clearly larger. So this page does not claim better models. On the test part, one score was even slightly lower ([below](#translation)).

## Translation

The test part is one novel by an author who is not in the training part: "The Adventures of Tom Sawyer" with 4,516 pairs. It was opened once, after all trainings had ended.

- **The models translate, but weakly.** All ten reach a BLEU of 3.77 to 3.96 and a chrF of 27.1 to 28.0. With the source of another sentence of almost the same length, the same models reach at most 0.20 and 18.4. So they do use the source, by the [rule fixed beforehand](docs/protocol.md#test-part). But most translations are wrong, as the examples below show.
- **Loss and BLEU show no clear difference between the strategies.** The differences from random batches are at most 0.10 in loss and 0.09 in BLEU. In loss, they go both ways with either strategy. In BLEU, every 95% interval contains 0.
- **chrF is slightly lower without random batches,** by 0.1 to 0.9 in all six comparisons. The second run with random batches is also 0.5 lower than the first, so this may be chance. A small disadvantage cannot be ruled out ([all scores](docs/results/README.md#test-part)).

Six test sentences, chosen by a random number and not by quality, translated by the token budget model of the first repeat:

<!-- examples -->
| English | German reference | Translation of the model |
| --- | --- | --- |
| Tom said: "Say, Jim, I'll fetch the water if you'll whitewash some." | Er sagte also: ,,Du, Jim, ich will Wasser holen, wenn du inzwischen anstreichen willst." | Ich sagte: »Stimme Jeimpfe ich mich holen, wenn Sie das Wasser wüßten.« |
| One of 'em's old Muff Potter's voice." | Die eine Stimme gehört dem alten Muff Potter!" | Einer von alten Potten Potten.« |
| "I dono--peep through the crack. Quick!" | ,,Ich weiß nicht -- schau durch die Ritze -- schnell!" | »Ich dort, ich fühle mich durch den Raum!« |
| "And you shut him up sharp." "I lay I did! | ,,Und du leuchtetest ihm ordentlich heim." | »Und Sie sind geschlossen!« |
| Did you carry anything there with you." | Hattet Ihr irgend etwas mit?" | Haben Sie etwas zu Ihnen gebrauchen!« |
| Mrs. Thatcher recognized the ribbon and cried over it. | Frau Thatcher erkannte das Band und brach in Tränen aus. | Mrs. D Dent erkannte die Ritterkeit und rief sie über sie. |
<!-- end -->

## What this means for hardware

These are conclusions from the measurements above, not measurements of their own.

- **Useful work counts, not only peak performance.** A faster device calculates padding faster, too. With random batches, about two thirds of the places were padding on every device. Removing that work needs no new hardware.
- **The longest sentences decide how much memory is needed.** On a device with little memory, capacity limits the largest batch and not the average one. Here, sorted batches of 16 needed a quarter of the memory of batches of 64 and lost no time.
- **Irregular shapes cost capacity.** Freed pieces that do not fit the next batch stay reserved. Random batches of 64 reserved more than twice as much as they used at most.
- **Small batches need work outside of the model.** Forming and moving each batch takes time, and on the GPU that decided between the two sorted strategies. The best strategy depends on the device.

Bandwidth, utilization and energy were not measured.

## Data

[OPUS Books](https://opus.nlpl.eu/legacy/Books.php): English and German sentences from eleven books, aligned by András Farkas. Free for personal, educational and research use. **Apart from the six test sentences above, the text is not in this repository,** and neither are the vocabulary and the trained weights.

<!-- data -->
| Part | Authors | Pairs | Tokens, English / German | Median length | 95th percentile | Longest | Unknown tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Training | Bronte, Flaubert, Hugo, Kafka, Machiavelli, Tolstoy | 44,133 | 1,293,981 / 1,448,270 | 24 / 27 | 72 / 82 | 128 / 128 | 0.00% |
| Validation | Carroll, Poe | 1,373 | 49,838 / 51,124 | 28 / 29 | 90 / 94 | 243 / 238 | 0.03% |
| Test | Twain | 4,516 | 110,424 / 119,052 | 18 / 20 | 64 / 67 | 276 / 230 | 0.00% |
<!-- end -->

- **Split by author.** All sentences come from a few books. With a random split, neighbouring sentences would stand on both sides. Here, no author and no sentence is in two parts. That makes the test hard, and honest.
- **Only the archive of OPUS names the book of each sentence.** The copy on Hugging Face does not, so it is not used.
- **Removed from the training part:** 637 pairs that share a side with the other parts, such as "Yes.", 131 duplicates, and 675 pairs with more than 128 tokens on a side (1.5% of the pairs, 7.2% of the tokens). Validation and test keep their long sentences.
- **Vocabulary:** 8,000 subwords for both languages together (byte pair encoding), learned from the training part only. The tokens 0 to 3 are padding, begin, end and unknown.

## Try it

Python 3.11 or later, on Linux or on a Mac with Apple Silicon.

```bash
git clone https://github.com/eunsolch/attention-is-all-you-need-pytorch.git
cd attention-is-all-you-need-pytorch
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

**How much padding does each strategy need?** With the lengths of the real training pairs:

```python
import numpy as np
from seq2seq_batching.batching import size_class, update_groups
from seq2seq_batching.work import work

lengths = np.load("docs/results/lengths.npz")
source, target = lengths["source"].astype(int), lengths["target"].astype(int)
groups = update_groups(len(source), seed=0, epoch=1)

for strategy in size_class(16).values():
    batches = [b for group in groups for b in strategy.divide(group, source, target)]
    found = work(batches, source, target)
    print(f"{strategy.name}: {found.padding:.0%} padding, {found.batches} batches")

# random-16: 62% padding, 2759 batches
# length-16: 13% padding, 2759 batches
# budget-4096: 19% padding, 888 batches
```

**Do all strategies give the same gradient?** With a tiny model and random words:

```python
import numpy as np
import torch
from seq2seq_batching.batching import Strategy, pad
from seq2seq_batching.config import BOS, EOS, TransformerConfig
from seq2seq_batching.loss import accumulate
from seq2seq_batching.model import Transformer

rng = np.random.default_rng(0)
words = [rng.integers(4, 100, n) for n in rng.integers(1, 30, 64)]
source, target = [np.array([*w, EOS]) for w in words], [np.array([BOS, *w[::-1], EOS]) for w in words]
lengths = np.array([len(s) for s in source])

torch.manual_seed(0)
model = Transformer(TransformerConfig(vocab_size=100, width=32, heads=2, mlp_width=64, dropout=0.0)).double()
gradients = []
for strategy in (Strategy("random", pairs=64), Strategy("random", pairs=8), Strategy("length", pairs=8), Strategy("budget", budget=400)):
    model.zero_grad()
    batches = strategy.divide(np.arange(64), lengths, lengths)
    accumulate(model, [(pad([source[i] for i in b]), pad([target[i] for i in b])) for b in batches], tokens=int(lengths.sum()))
    gradients.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
print(all(torch.allclose(g, gradients[0], rtol=0, atol=1e-12) for g in gradients))

# True
```

## Reproduce

```bash
pip install -c constraints.txt -e ".[data,evaluation,report,test]"    # the versions used here, Python 3.12 or later
pytest                                               # no download, no training
python tools/audit_original.py                       # what was wrong in the original code
python -m benchmarks.padding --out artifacts/padding # some seconds, needs only the published lengths
```

On a Mac with Apple Silicon:

```bash
OUT=artifacts/my-mac                                 # ignored by Git, the published results stay untouched
python -m benchmarks.latency --out $OUT              # about 75 minutes, needs mains power and no other programs
python -m benchmarks.memory --out $OUT               # about 30 minutes
python -m benchmarks.report --results $OUT

python -m seq2seq_batching.prepare                   # downloads 5 MB, checks it, splits it and learns the vocabulary
python -m seq2seq_batching.train speed               # about 15 minutes
python -m seq2seq_batching.train rates               # about an hour
python -m seq2seq_batching.train final               # about 8 hours
python -m seq2seq_batching.final_test                # about an hour
python -m benchmarks.training --out $OUT             # collects your own training and test results
python -m benchmarks.report --results $OUT           # the same report, now with all of them
```

The corpus, the weights and the results of the trainings are stored in `~/.cache/seq2seq-batching`, or in the folder that `SEQ2SEQ_DATA` names. The benchmarks and the trainings continue after an interruption, and a training loses at most one epoch. `train speed` has only one, and `final_test` writes its results at the end, so these two start again. The rules were [written down](docs/protocol.md) and pushed before the final measurements and trainings. All results: [docs/results](docs/results/README.md).

## Structure

```
src/seq2seq_batching/   model, three strategies, loss, data, training, translation, evaluation
benchmarks/             padding, time and memory, and the report made from all raw results
tests/                  small random models and made-up sentences, no download
tools/                  audit of the original code
docs/                   audit, history, rules, results
```

[CI](.github/workflows/ci.yml) runs the tests on Linux and on Apple Silicon. One more job follows the [installation](#try-it) with the newest version of every package and runs both examples. CI downloads no corpus, trains nothing and never checks speed.

## Limits

- **One laptop, one model size, one corpus.** 7.6 million weights and 44,133 training pairs. How large the gain is depends on how different the sentence lengths are.
- **No NVIDIA GPU was used.** The code accepts `--device cuda`, but that was never run.
- **At most 128 tokens per side.** With much longer sequences, the attention work would count more, and the strategies could rank differently.
- **Only the smallest class was trained.** For the two larger ones, there are only measurements of time and memory.
- **One optimizer step for 512 pairs.** Sorting happens inside this group. Many programs make one step after every batch instead. Then sorting also changes which sentences are learned together, and that was not tested.
- **The minutes are those of a warm laptop without a fan.** The thermal state was "serious" in 99% of the updates. The ratios compare neighbouring turns.
- **The learning rate was chosen with the token budget** and used for all three strategies. Another one might suit random batches better.
- **Small differences in quality cannot be judged.** There are three repeats, and only one pair of equal runs shows the influence of chance.
- **The models were not trained to the end.** Every run had its lowest loss in the last epoch. The translations are greedy, without beam search.

## Where this started

The first version was a tutorial after the paper. **Its architecture and masks were right.** But dropout could not be switched off, the start values hid the positions, long sentences were dropped silently, neighbouring sentences stood in training and validation, and three of the scripts, copied from a notebook that did run, could not run on their own. The [audit](docs/audit.md) lists everything that was found, and tests put the main defects back to show that they would be noticed now. The old training result is [kept as a historical, unverified number](docs/history.md#the-old-training-result). The new version was built with AI assistance.

## References

1. Ashish Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017. The architecture, the learning rate schedule, and batches by approximate length.
2. Jörg Tiedemann, [Parallel Data, Tools and Interfaces in OPUS](https://aclanthology.org/L12-1246/), LREC 2012. The corpus.
3. Matt Post, [A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/), 2018. sacreBLEU.
4. Maja Popović, [chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/), 2015.

## License

MIT ([LICENSE](LICENSE)). The corpus and the paper have their own terms: [THIRD_PARTY.md](THIRD_PARTY.md).
