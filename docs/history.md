# Where the code came from, and the old result

## Origin of the original files

| File in commit [`2088ae1`](https://github.com/eunsolch/attention-is-all-you-need-pytorch/tree/2088ae1bb7c018241c098efe959a0cf9cf688b38) | Source | Today |
|---|---|---|
| `model.py` | Own work after the paper, with standard names | Corrected, now `src/seq2seq_batching/model.py` |
| `data.py` | Own work. The names `tokenize_de` and `tokenize_en` also stand in [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/), which the old README named as a reference | Replaced by `corpus.py` and `prepare.py` |
| `train.py`, `mask.py`, `visualization.py` | Cells of the notebook | Replaced by `train.py` and `model.py`, or removed |
| `attention.ipynb` | Own work, with the stored output of the training | Removed. The numbers are below |
| `assets/figure1.png` to `figure4.png` | Figures and formulas of the [paper](https://arxiv.org/abs/1706.03762) by Vaswani et al. | Removed. The MIT License of this repository cannot cover them |
| `assets/figure5.png` | Own plot of the old training | Removed. The numbers are below |

`model.py`, `mask.py`, `data.py` and `train.py` were compared line by line with The Annotated Transformer, with PyTorch's example of a Transformer language model, and with [hyunwoongko/transformer](https://github.com/hyunwoongko/transformer), a widely used implementation. Only short standard lines are the same, such as `self.w_q = nn.Linear(d_model, d_model)`. The removed files remain in the Git history.

## The old training result

**Historical and not verified.** It was not repeated.

| | Value | Source |
|---|---|---|
| Epochs | 100 | Notebook and `train.py`. The old README said 3 |
| Training loss, first and last epoch | 5.29 and 0.11 | Stored output |
| Lowest validation loss | about 3.6, near epoch 9 | Read from the plot |
| Validation loss after 100 epochs | about 7.1 | Read from the plot |
| Highest accuracy | about 36.5%, near epoch 9 | Read from the plot |

Model: 512 wide, 6 + 6 layers, vocabularies of 12,470 and 17,332 words, in Google Colab on a T4.

**The accuracy is not translation quality.** It says how often the model guessed the next word when it was shown the correct beginning of the German sentence. Text was in lower case, long sentences were left out, and a guess of "unknown word" counted as right wherever the word was unknown. The best of 100 epochs was read from the same data on which it is reported. The model never translated a sentence by itself, and there was no BLEU.

The numbers also cannot be compared with those of this project: the split, the vocabulary and the counting of tokens are different.
