# Third-party notices

## Text corpus

**OPUS Books, German-English**, release 2018-03-03, https://opus.nlpl.eu/legacy/Books.php
Books that were aligned by András Farkas (http://www.farkastranslations.com/bilingual_books.php) and published by OPUS, which calls them copyright-free. Terms of use: "All texts are freely available for personal, educational and research use. Commercial use (e.g. reselling as parallel books) and mass redistribution without explicit permission are not granted. Please acknowledge the source when using the data!"

**The corpus is not part of this repository**, and neither are the vocabulary and the trained weights that were made from it. `seq2seq_batching.corpus` downloads it from OPUS. Published are only counts, sequence lengths and scores, and a few single sentences of Mark Twain's "Tom Sawyer" as examples.

**Not every text in it is free of copyright.** Of the English sentences of the two books by Kafka with at least six words, 98% and 99.7% stand word for word in the translations by David Wyllie at Project Gutenberg ([7849](https://www.gutenberg.org/ebooks/7849), [5200](https://www.gutenberg.org/ebooks/5200)), which are under his copyright. They were used here only on one computer for training, and no sentence of them is shown.

J. Tiedemann, 2012, Parallel Data, Tools and Interfaces in OPUS. In Proceedings of the 8th International Conference on Language Resources and Evaluation (LREC 2012).

## Paper

**Attention Is All You Need**, https://arxiv.org/abs/1706.03762, Ashish Vaswani et al., 2017.
The model follows this paper. `assets/figure1.png` to `figure4.png` in the Git history of this repository show figures and formulas of the paper. The MIT License of this repository does not cover them. The current files contain none of them.

## Teaching material

**The Annotated Transformer**, https://github.com/harvardnlp/annotated-transformer, MIT License, Harvard NLP.
The first README of this repository named it as a reference. A comparison line by line found only short standard lines in common, such as the names `tokenize_de` and `tokenize_en`, which are no longer used.

## Software

PyTorch, NumPy, tokenizers (Hugging Face), sacreBLEU and Matplotlib are installed as packages under their own licenses. No code was copied from them.
