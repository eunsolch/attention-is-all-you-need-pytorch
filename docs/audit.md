# Audit of the first version

Commit [`2088ae1`](https://github.com/eunsolch/attention-is-all-you-need-pytorch/tree/2088ae1bb7c018241c098efe959a0cf9cf688b38) from August 2025. The original files were executed in memory. `python tools/audit_original.py` repeats it (for the numbers about the old batches, `python -m seq2seq_batching.corpus` has to download the corpus first), and [tests](../tests/test_audit.py) check the main findings.

## What was right

**The architecture and the masks.** With the same weights, the original gives the same result as PyTorch's own Transformer layers (largest difference 1e-15 in float64): attention, cross-attention, causal mask, padding masks, LayerNorm after each part. Later tokens and additional padding change nothing. The target was shifted correctly, and padding was excluded from the loss of each batch.

One condition: a row that is only padding gives NaN. The original data never contained one. Now `batching.pad` refuses it.

## Defects

| Part | Finding | Cause | Now |
|---|---|---|---|
| **Dropout** | `Transformer(dropout=0)` still drops 10%. Two equal calls give different results | `PositionalEncoding(d_model)` never receives the setting | One setting for all places, with a test |
| **Start values** | Embeddings are 32 times larger than the positions (22.7 against 0.71). In the first layer, the highest attention weight is 0.99 on average: every word looks at only one | Embeddings with spread 1 are multiplied by sqrt(512). The paper multiplies, too, but names no start values. The factor makes sense with small ones | Spread 1 / sqrt(width), so both have a similar size |
| **Feed-forward** | Always 2,048 wide | `Encoder` and `Decoder` call `FeedForward(d_model)` | `mlp_width` in the settings |
| | Its `dropout` argument has no effect, although the README describes dropout there | It is never used | Removed. The paper has none there |
| **Loss** | The reported loss is the mean of the batch means, so batches with few words count too much | `total_loss / len(train_loader)` | Sum over all real tokens, divided by their number |
| **Batches** | 32 random pairs: about half of all places are padding | No sorting | Three strategies, the topic of this project |
| **Filter** | Pairs with more than 40 words on a side are dropped without a message: 20% of the pairs, but 45% of all words. Validation too | `MAX_LEN = 40` in `preprocess` | 128 subwords, for training only, and reported |
| **Split** | Random and without a seed, although all sentences come from 11 books. Neighbours and duplicates land on both sides. No test part | `train_test_split(test_size=0.1)` | By author, without shared sentences, with a test part |
| **Training** | Constant learning rate without warm-up (named in the old README), no seed, nothing saved | | As in the paper, with checkpoints |
| **Evaluation** | Only next-word accuracy with the correct beginning given. "Unknown word" counts as right | Only `<pad>` is excluded | Also BLEU and chrF of real translations, and a control |
| **Decoding** | Missing (named in the old README) | | `decode.greedy` |
| **Scripts** | `mask.py`, `train.py` and `visualization.py` stop at once | They are notebook cells and use names that are never defined, such as `src_vocab` | A package with commands |
| | `data.py` downloads the corpus and needs two language models as soon as it is imported | Code outside of functions | Nothing happens on import |
| **README** | 3 epochs, but code and notebook ran 100 | | [History](history.md) |
| | The paper is said to show uses in computer vision | It is about translation | Rewritten |

## The loss matters more once batches are sorted

The mean of batch means was only a small mistake in a reported number. It would become a serious one for a gradient from several batches. Example with made-up lengths, 128 pairs in batches of 16, error of the gradient against one big batch:

| | Random batches | Sorted by length |
|---|---|---|
| Sum of losses / all real tokens | 2e-15 | 2e-15 |
| Mean of batch means | 14% | 72% |

A batch of short sentences would get the same weight as a batch of long ones. So sorting without the right normalization changes what the model learns.

## Padding of the old batches

About 50% with the limit of 40 words. This was recalculated with a simple rule for words instead of the original language models, which gives almost the same number of batches and vocabulary sizes as the stored output of the notebook. The higher values in the README of this project belong to its own data, which keeps long sentences.
