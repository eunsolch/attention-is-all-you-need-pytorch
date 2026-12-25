# All results

Every table on this page is generated from the raw files in this folder by `python -m benchmarks.report`. The rules are in [protocol.md](../protocol.md), pushed before the final measurements and trainings. Machine: Apple M2, 8 GB of memory, no fan, macOS 27.3.1, PyTorch 2.16.0, float32, 4 threads on the CPU.

A **place** is one position in a batch, with a real token or with padding.

## Data

<!-- books -->
| Book | Pairs in the corpus | Part | Pairs used |
| --- | --- | --- | --- |
| Bronte Charlotte-Jane Eyre | 8,784 | Training | 8,478 |
| Carroll Lewis-Alice in wonderland | 1,103 | Validation | 1,101 |
| Flaubert Gustave-Madame Bovary | 5,908 | Training | 5,704 |
| Hugo Victor-Notre Dame de Paris | 9,017 | Training | 8,764 |
| Kafka Franz-Prozess | 3,378 | Training | 3,357 |
| Kafka Franz-Verwandlung | 675 | Training | 653 |
| Machiavelli Niccolo Principe | 682 | Training | 627 |
| Poe Edgar Allan-Fall of the House of Usher | 272 | Validation | 272 |
| Tolstoy Leo-Anna Karenina vol1 | 9,072 | Training | 8,774 |
| Tolstoy Leo-Anna Karenina vol2 | 8,060 | Training | 7,776 |
| Twain Mark-Tom Sawyer | 4,516 | Test | 4,516 |
<!-- end -->

51,467 pairs in the corpus. From the training part, 637 pairs were removed because one side also stands in another part, then 131 duplicates, then 675 pairs with more than 128 tokens on a side. Two validation pairs share a side with the test part and were removed as well. Validation and test keep their long sentences.

The limit of 128 tokens cuts only the end of the distribution: the median stays at 24 English and 27 German tokens, the mean falls from 31.0 and 34.9 to 29.3 and 32.8, and the 99th percentile from 124 and 141 to 98 and 109.

## Padding and attention work

This figure and the tables are calculated from the lengths of all training pairs. Nothing here is a measured time.

![Two bar charts for three classes. Padding: 62% to 70% with random batches, 13% to 27% with length-aware batches, 19% to 33% with a token budget. Attention work: a quarter to a third of random batches with both other strategies.](padding.png)

### Batch sizes of the token budget

<!-- sizes -->
| Class | Smallest batch | 25% | Median | 75% | Largest batch | Batches with 128 pairs |
| --- | --- | --- | --- | --- | --- | --- |
| 16 pairs / 4,096 tokens | 1 | 27 | 41 | 68 | 128 | 1% |
| 32 pairs / 8,192 tokens | 1 | 50 | 77 | 122 | 128 | 22% |
| 64 pairs / 16,384 tokens | 13 | 64 | 128 | 128 | 128 | 57% |
<!-- end -->

Pairs in a batch, five epochs. The long sentences come in small batches and the short ones in large batches. The smallest ones hold what is left at the end of a group. The other two strategies always have 16, 32 or 64 pairs. In the largest class, more than half of the batches end at the limit of 128 pairs and not at the budget.

### More pairs to sort from

<!-- groups -->
| Pairs in an update | Random | Length-aware | Token budget |
| --- | --- | --- | --- |
| 128 | 66.5% | 37.1% | 48.2% |
| 256 | 66.5% | 25.3% | 35.8% |
| 512 | 66.5% | 17.6% | 25.8% |
| 1024 | 66.5% | 13.2% | 18.4% |
| 2048 | 66.5% | 10.9% | 13.9% |
<!-- end -->

Class of 32 pairs and 8,192 tokens, one epoch. Random batches gain nothing from a larger group. Sorted ones do, because their neighbours become more similar. But one group is one step of the optimizer, so larger groups also mean fewer steps in an epoch. All measurements here use 512. This table and the next two show the first epoch only. The [tables of the three classes](../../README.md#what-padding-wastes) are means of five epochs.

### What to sort by

<!-- keys -->
| Sorted by | Length-aware: padding | Token budget: padding | Length-aware: attention work | Token budget: attention work |
| --- | --- | --- | --- | --- |
| longer side | 17.6% | 25.8% | 20.1 | 22.8 |
| source + target | 23.8% | 30.8% | 22.6 | 25.4 |
| target | 27.1% | 35.3% | 23.7 | 27.6 |
| source | 28.3% | 33.9% | 24.7 | 27.2 |
<!-- end -->

Padding, and attention work per pair in thousands, for the same class. The longer side of a pair works best: it decides how wide a batch has to be.

### A limit for attention work

<!-- limit -->
| Budget of 8,192 tokens | Batches per epoch | Padding | Attention work per pair, thousands | Largest attention work of one batch, millions |
| --- | --- | --- | --- | --- |
| without a limit for attention | 542 | 25.8% | 22.8 | 4.72 |
| with a limit for attention | 860 | 20.7% | 19.0 | 1.18 |
<!-- end -->

A budget of tokens treats 128 short pairs and 16 long ones alike, but the attention work grows with the square of the length. `Strategy("budget", budget=..., attention=...)` can limit that, too. With a limit of a quarter of the largest possible value, no batch needs more than 1.18 million comparisons instead of 4.72 million. The price is 59% more batches. This was calculated and tested, but not measured, because here no sequence is longer than 128 tokens and time does not follow the attention work (see below).

## Time

### One update

<!-- ratios -->
| Device | Class | Random to length-aware | Length-aware to token budget | Random to token budget |
| --- | --- | --- | --- | --- |
| CPU | 16 pairs / 4,096 tokens | 2.15 (2.09 to 2.20), faster | 1.05 (0.98 to 1.06), no clear difference | 2.25 (2.11 to 2.30), faster |
| CPU | 32 pairs / 8,192 tokens | 2.64 (2.60 to 2.71), faster | 0.91 (0.90 to 0.92), slower | 2.40 (2.36 to 2.46), faster |
| CPU | 64 pairs / 16,384 tokens | 2.55 (2.48 to 3.39), faster | 0.91 (0.86 to 0.92), slower | 2.32 (2.28 to 2.91), faster |
| Apple GPU | 16 pairs / 4,096 tokens | 2.11 (1.98 to 2.59), faster | 1.20 (0.99 to 1.34), no clear difference | 2.54 (2.42 to 2.66), faster |
| Apple GPU | 32 pairs / 8,192 tokens | 2.58 (2.41 to 2.65), faster | 0.93 (0.90 to 1.05), no clear difference | 2.39 (2.32 to 2.54), faster |
| Apple GPU | 64 pairs / 16,384 tokens | 2.47 (2.36 to 2.64), faster | 0.94 (0.92 to 0.98), no clear difference | 2.31 (2.25 to 2.51), faster |
<!-- end -->

How many times as fast the second strategy is, calculated within each round with the same sentences: median (lowest to highest of six rounds). "Faster" and "slower" are written only beyond 2% in all six rounds. A value below 1 means slower.

<!-- throughput -->
| Device | Class | Random | Length-aware | Token budget |
| --- | --- | --- | --- | --- |
| CPU | 16 pairs / 4,096 tokens | 7,183 (6,946 to 7,462) | 15,629 (14,872 to 15,715) | 16,403 (14,640 to 16,613) |
| CPU | 32 pairs / 8,192 tokens | 5,795 (5,676 to 5,915) | 15,466 (14,765 to 15,578) | 13,975 (13,553 to 14,109) |
| CPU | 64 pairs / 16,384 tokens | 5,153 (3,902 to 5,288) | 13,162 (12,894 to 13,486) | 11,961 (11,336 to 12,225) |
| Apple GPU | 16 pairs / 4,096 tokens | 14,912 (14,376 to 15,510) | 31,661 (28,405 to 38,021) | 37,709 (37,339 to 38,398) |
| Apple GPU | 32 pairs / 8,192 tokens | 13,090 (12,595 to 13,367) | 33,637 (31,747 to 34,265) | 31,240 (30,127 to 33,362) |
| Apple GPU | 64 pairs / 16,384 tokens | 12,645 (11,035 to 12,997) | 30,958 (28,911 to 31,895) | 29,097 (27,684 to 29,556) |
<!-- end -->

Real tokens per second, without padding: median (lowest to highest round).

### End to end

<!-- whole -->
| Device | Class | Random to length-aware | Length-aware to token budget | Random to token budget |
| --- | --- | --- | --- | --- |
| CPU | 16 pairs / 4,096 tokens | 2.15 (2.09 to 2.19), faster | 1.05 (0.90 to 1.06), no clear difference | 2.25 (1.93 to 2.29), faster |
| CPU | 32 pairs / 8,192 tokens | 2.64 (2.62 to 2.71), faster | 0.90 (0.90 to 0.91), slower | 2.39 (2.35 to 2.43), faster |
| CPU | 64 pairs / 16,384 tokens | 2.55 (2.48 to 2.76), faster | 0.91 (0.83 to 0.92), slower | 2.31 (2.28 to 2.36), faster |
| Apple GPU | 16 pairs / 4,096 tokens | 2.03 (1.90 to 2.06), faster | 1.14 (1.11 to 1.18), faster | 2.29 (2.25 to 2.36), faster |
| Apple GPU | 32 pairs / 8,192 tokens | 2.18 (2.13 to 2.23), faster | 1.07 (1.04 to 1.10), faster | 2.30 (2.29 to 2.39), faster |
| Apple GPU | 64 pairs / 16,384 tokens | 2.42 (2.36 to 2.45), faster | 0.96 (0.95 to 0.97), slower | 2.31 (2.28 to 2.34), faster |
<!-- end -->

The same ratios with dividing the group, padding, and moving the tensors to the device. On the GPU, every batch has to be moved, so few batches are an advantage.

### Parts of an update

<!-- parts -->
| Device | Class | Strategy | Batches per update | Forward | Backward | Returning memory | Optimizer step | Whole update, end to end |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CPU | 16 pairs / 4,096 tokens | Random | 32.0 | 2,262 ms | 2,177 ms | 0 ms | 11 ms | 4,481 ms |
| CPU | 16 pairs / 4,096 tokens | Length-aware | 32.0 | 986 ms | 1,064 ms | 0 ms | 11 ms | 2,060 ms |
| CPU | 16 pairs / 4,096 tokens | Token budget | 10.3 | 969 ms | 1,002 ms | 0 ms | 11 ms | 1,988 ms |
| CPU | 32 pairs / 8,192 tokens | Random | 16.0 | 2,825 ms | 2,730 ms | 0 ms | 11 ms | 5,544 ms |
| CPU | 32 pairs / 8,192 tokens | Length-aware | 16.0 | 1,014 ms | 1,037 ms | 0 ms | 11 ms | 2,068 ms |
| CPU | 32 pairs / 8,192 tokens | Token budget | 6.5 | 1,147 ms | 1,136 ms | 0 ms | 11 ms | 2,297 ms |
| CPU | 64 pairs / 16,384 tokens | Random | 8.0 | 3,278 ms | 3,052 ms | 0 ms | 11 ms | 6,331 ms |
| CPU | 64 pairs / 16,384 tokens | Length-aware | 8.0 | 1,217 ms | 1,206 ms | 0 ms | 11 ms | 2,439 ms |
| CPU | 64 pairs / 16,384 tokens | Token budget | 5.0 | 1,353 ms | 1,331 ms | 0 ms | 11 ms | 2,712 ms |
| Apple GPU | 16 pairs / 4,096 tokens | Random | 32.0 | 770 ms | 1,471 ms | 0 ms | 7 ms | 2,100 ms |
| Apple GPU | 16 pairs / 4,096 tokens | Length-aware | 32.0 | 408 ms | 706 ms | 0 ms | 7 ms | 1,037 ms |
| Apple GPU | 16 pairs / 4,096 tokens | Token budget | 10.3 | 342 ms | 573 ms | 0 ms | 7 ms | 911 ms |
| Apple GPU | 32 pairs / 8,192 tokens | Random | 16.0 | 803 ms | 1,640 ms | 87 ms | 7 ms | 2,358 ms |
| Apple GPU | 32 pairs / 8,192 tokens | Length-aware | 16.0 | 345 ms | 797 ms | 68 ms | 7 ms | 1,075 ms |
| Apple GPU | 32 pairs / 8,192 tokens | Token budget | 6.5 | 349 ms | 714 ms | 0 ms | 7 ms | 996 ms |
| Apple GPU | 64 pairs / 16,384 tokens | Random | 8.0 | 884 ms | 1,671 ms | 118 ms | 10 ms | 2,535 ms |
| Apple GPU | 64 pairs / 16,384 tokens | Length-aware | 8.0 | 347 ms | 741 ms | 47 ms | 7 ms | 1,036 ms |
| Apple GPU | 64 pairs / 16,384 tokens | Token budget | 5.0 | 361 ms | 735 ms | 44 ms | 7 ms | 1,090 ms |
<!-- end -->

Medians. On the GPU, the parts were timed in a pass of their own with waiting after each part, so together they take longer than one update. The column "Returning memory" belongs to that pass, too. The other passes returned memory more often, as the next table shows.

### Returned memory

<!-- returned -->
| Class | Strategy | First pass | Update alone (main value) | Parts of an update | End to end |
| --- | --- | --- | --- | --- | --- |
| 16 pairs / 4,096 tokens | Random | 21 of 24 | 21 of 24 | 0 of 24 | 0 of 24 |
| 16 pairs / 4,096 tokens | Length-aware | 0 of 24 | 4 of 24 | 2 of 24 | 0 of 24 |
| 16 pairs / 4,096 tokens | Token budget | 0 of 24 | 0 of 24 | 0 of 24 | 0 of 24 |
| 32 pairs / 8,192 tokens | Random | 24 of 24 | 24 of 24 | 16 of 24 | 20 of 24 |
| 32 pairs / 8,192 tokens | Length-aware | 14 of 24 | 20 of 24 | 18 of 24 | 21 of 24 |
| 32 pairs / 8,192 tokens | Token budget | 16 of 24 | 17 of 24 | 2 of 24 | 5 of 24 |
| 64 pairs / 16,384 tokens | Random | 24 of 24 | 24 of 24 | 24 of 24 | 24 of 24 |
| 64 pairs / 16,384 tokens | Length-aware | 24 of 24 | 24 of 24 | 22 of 24 | 24 of 24 |
| 64 pairs / 16,384 tokens | Token budget | 24 of 24 | 24 of 24 | 24 of 24 | 24 of 24 |
<!-- end -->

After every batch, the free pieces are returned if more than 3 GB is reserved ([rules](../protocol.md#what-is-compared)). The table counts the updates on the GPU in which that happened. In the larger classes it is normal. **In the class of 16 it is rare in the training, 2 of 17,400 updates, but it distorts two ratios of the update alone:**

- **2.54 from random batches to the budget is too high for real use.** In the main pass, 21 of 24 updates with random batches returned memory, and none with the budget did. End to end, neither did, and there the ratio is 2.29. In the training it was 2.27.
- **1.20 from length-aware batches to the budget is not a gain of the budget.** Each of the six processes with sorted batches of 16 returned memory once. The update in which this happens takes 1.7 to 2.1 times as long as the others. By chance it was in the main pass in four of the six rounds, with 1.5 to 1.8 s. The median of the other 20 updates is 0.83 s, against 0.85 s with the budget. The rule of all six rounds says "no clear difference", and that is right.

The 2.11 from random to length-aware batches is not too high. Both sides contain such updates, and those on the sorted side lower the ratio more than the others raise it. The returned memory is also the reason why random batches of 16 take longer for the update alone (2,174 ms) than end to end (2,100 ms).

### New shapes on the GPU

<!-- first -->
| Class | Strategy | Shapes already seen | First pass | Difference | Batches with a new shape |
| --- | --- | --- | --- | --- | --- |
| 16 pairs / 4,096 tokens | Random | 2,174 ms | 2,214 ms | +2% | 95% |
| 16 pairs / 4,096 tokens | Length-aware | 845 ms | 841 ms | -1% | 53% |
| 16 pairs / 4,096 tokens | Token budget | 847 ms | 852 ms | +1% | 93% |
| 32 pairs / 8,192 tokens | Random | 2,477 ms | 2,505 ms | +1% | 97% |
| 32 pairs / 8,192 tokens | Length-aware | 941 ms | 929 ms | -1% | 71% |
| 32 pairs / 8,192 tokens | Token budget | 981 ms | 981 ms | +0% | 96% |
| 64 pairs / 16,384 tokens | Random | 2,581 ms | 2,603 ms | +1% | 98% |
| 64 pairs / 16,384 tokens | Length-aware | 1,032 ms | 1,039 ms | +1% | 79% |
| 64 pairs / 16,384 tokens | Token budget | 1,099 ms | 1,116 ms | +2% | 88% |
<!-- end -->

### Conditions

One of 109 measurements was repeated: random batches of 64 on the GPU in the first round, because the thermal state was "serious" afterwards. All others ended in "nominal" or "fair". In the fifth round, two of the four updates with random batches of 64 on the CPU took 9.2 and 9.3 s instead of about 6.3 s. The cause is unknown. By the rules, a time is never a reason to repeat, so the value stays, and the highest ratio of 3.39 comes from it.

## Memory

<!-- memory -->
| Device | Class | Strategy | Highest in use, above weights and optimizer | Reserved by PyTorch after 4 updates, if nothing is returned |
| --- | --- | --- | --- | --- |
| CPU | 16 pairs / 4,096 tokens | Random | 522 MB (517 to 525) | not available |
| CPU | 16 pairs / 4,096 tokens | Length-aware | 504 MB (493 to 506) | not available |
| CPU | 16 pairs / 4,096 tokens | Token budget | 513 MB (512 to 514) | not available |
| CPU | 32 pairs / 8,192 tokens | Random | 1,014 MB (1,005 to 1,020) | not available |
| CPU | 32 pairs / 8,192 tokens | Length-aware | 1,007 MB (985 to 1,011) | not available |
| CPU | 32 pairs / 8,192 tokens | Token budget | 1,011 MB (1,003 to 1,022) | not available |
| CPU | 64 pairs / 16,384 tokens | Random | 1,980 MB (1,968 to 2,011) | not available |
| CPU | 64 pairs / 16,384 tokens | Length-aware | 2,014 MB (1,968 to 2,020) | not available |
| CPU | 64 pairs / 16,384 tokens | Token budget | 2,044 MB (2,004 to 2,052) | not available |
| Apple GPU | 16 pairs / 4,096 tokens | Random | 499 MB (493 to 508) | 2,298 MB (1,266 to 2,298) |
| Apple GPU | 16 pairs / 4,096 tokens | Length-aware | 464 MB (457 to 474) | 1,284 MB (1,268 to 2,292) |
| Apple GPU | 16 pairs / 4,096 tokens | Token budget | 486 MB (480 to 491) | 1,228 MB (1,194 to 1,228) |
| Apple GPU | 32 pairs / 8,192 tokens | Random | 941 MB (938 to 945) | 3,242 MB (3,234 to 4,266) |
| Apple GPU | 32 pairs / 8,192 tokens | Length-aware | 928 MB (905 to 931) | 2,300 MB (2,300 to 2,300) |
| Apple GPU | 32 pairs / 8,192 tokens | Token budget | 924 MB (923 to 947) | 2,212 MB (2,212 to 2,220) |
| Apple GPU | 64 pairs / 16,384 tokens | Random | 1,818 MB (1,806 to 1,843) | 5,276 MB (5,276 to 5,300), stopped in 3 of 3 |
| Apple GPU | 64 pairs / 16,384 tokens | Length-aware | 1,834 MB (1,796 to 1,838) | 4,356 MB (3,332 to 4,396) |
| Apple GPU | 64 pairs / 16,384 tokens | Token budget | 1,855 MB (1,840 to 1,860) | 4,324 MB (4,324 to 5,300), stopped in 1 of 3 |
<!-- end -->

Median of three workloads (lowest to highest), 1 MB is 1,048,576 bytes. **In use:** the highest value after any operation. Within a class, the medians of the strategies differ by at most 8%, and none is always the lowest. The coefficient of determination (R²) between the peak of a batch and its number of target places is 0.995 on both devices, and 0.90 or 0.92 for the attention work, over all 3,214 batches.

**Reserved:** what PyTorch took from the system, with free pieces. It takes them in large blocks, so the values jump by about 1 GB. The measurement stops above 4.5 GB: in all three workloads with random batches of 64, and in one of three with the budget of 16,384 tokens. For these, the real need is higher than the value in the table.

## Training

### Choice of the settings

<!-- pilot -->
| Learning rate | Lowest validation loss | In epoch |
| --- | --- | --- |
| 0.0005 | 4.9141 | 12 |
| 0.001 | 4.5467 | 12 |
| 0.002 | 4.2654 | 12 |
<!-- end -->

The learning rates were compared with the token budget only. Random and length-aware batches use the same rate without a search of their own.

The class of 16 pairs / 4,096 tokens had the fastest random batches ([rules](../protocol.md#result-of-the-pilot)). The final trainings ran from 0:00 to 7:45 on December 25, 2026, without an interruption.

### Quality

<!-- training -->
| Repeat | Batches | Lowest validation loss | Against random | Token accuracy | Epoch | Time of all updates |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Random | 4.0458 |  | 30.1% | 20 | 67 min |
| 1 | Length-aware | 4.0277 | -0.0181 | 30.1% | 20 | 34 min |
| 1 | Token budget | 4.0395 | -0.0062 | 29.7% | 20 | 29 min |
| 1 | Random, other dropout | 4.0463 | +0.0005 | 30.1% | 20 | 66 min |
| 2 | Random | 4.0713 |  | 29.6% | 20 | 67 min |
| 2 | Length-aware | 4.0419 | -0.0294 | 29.9% | 20 | 34 min |
| 2 | Token budget | 4.0406 | -0.0308 | 30.1% | 20 | 29 min |
| 3 | Random | 4.0571 |  | 29.8% | 20 | 66 min |
| 3 | Length-aware | 3.9925 | -0.0646 | 30.5% | 20 | 34 min |
| 3 | Token budget | 4.0493 | -0.0078 | 29.9% | 20 | 29 min |
<!-- end -->

<!-- quality -->
| Batches | Lowest validation loss against random, three repeats | Same strategy with other dropout: at the lowest loss | The same, largest difference in the last ten epochs | By the rule |
| --- | --- | --- | --- | --- |
| Length-aware | -0.0181, -0.0294, -0.0646 | 0.0005 | 0.0309 | better |
| Token budget | -0.0062, -0.0308, -0.0078 | 0.0005 | 0.0309 | better |
<!-- end -->

**The rule says "better", and this page does not rely on it.** The rule compares each difference with the distance of two runs that differ only in the random numbers of dropout. It looks only at their lowest losses, and these were almost equal by chance. In other epochs the same two runs were much further apart. A better rule would have used several such pairs. What the data do show: in none of the three repeats was the lowest validation loss of a strategy higher than that of random batches.

All runs had their lowest loss in the last epoch. The models would still improve with more training.

### Time of the updates

<!-- speed -->
| Step | Ratio of update times, median of three repeats (lowest to highest) | Turns | Range of single turns |
| --- | --- | --- | --- |
| Random to length-aware | 1.97 (1.97 to 1.98), faster | 240 | 1.85 to 2.46 |
| Length-aware to token budget | 1.15 (1.15 to 1.15), faster | 240 | 1.05 to 1.20 |
| Random to token budget | 2.27 (2.27 to 2.28), faster | 240 | 2.13 to 2.57 |
<!-- end -->

Ratios of neighbouring turns with the same groups of pairs. This is the complete time of an update, with dividing the group, padding, moving the tensors, and reading the loss.

- **The budget is faster here, although the [update alone](#one-update) shows no clear difference.** The training agrees with the measurement [end to end](#end-to-end): 1.15 and 1.14. In this class on the GPU, the end-to-end time is 6.0 ms per batch longer than the update alone with length-aware batches, and 6.2 ms with the budget. With 32.0 and 10.3 batches per update, that is as much as the whole difference. This is an explanation from two measurements, not a measurement of its own. For random batches of 16 and in the larger classes, the same calculation gives no usable value, because the two passes [returned memory](#returned-memory) in different numbers of updates.
- **Heat:** the thermal state was "serious" in 99% of the updates. The median update took 10% to 13% longer than in the benchmark, where the Mac was cool. So the minutes are those of a warm laptop without a fan. The ratios compare neighbours and are hardly affected.
- **Memory:** the limit of 3 GB was reached in 2 of 17,400 updates. Every turn starts with returning the free memory of the one before.

## Test part

Twain's "The Adventures of Tom Sawyer", 4,516 pairs. It was opened once, after the last training had ended. Every model has the weights of its best epoch on the validation part.

<!-- test -->
| Repeat | Batches | Loss | Perplexity | Token accuracy | BLEU | chrF |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Random | 4.592 | 98.7 | 26.7% | 3.83 | 28.01 |
| 1 | Length-aware | 4.609 | 100.4 | 26.7% | 3.77 | 27.48 |
| 1 | Token budget | 4.650 | 104.6 | 26.4% | 3.84 | 27.11 |
| 1 | Random, other dropout | 4.621 | 101.6 | 26.5% | 3.96 | 27.50 |
| 2 | Random | 4.566 | 96.2 | 26.5% | 3.87 | 27.66 |
| 2 | Length-aware | 4.563 | 95.8 | 26.9% | 3.81 | 27.26 |
| 2 | Token budget | 4.588 | 98.3 | 26.7% | 3.95 | 27.57 |
| 3 | Random | 4.620 | 101.5 | 26.6% | 3.79 | 27.92 |
| 3 | Length-aware | 4.515 | 91.4 | 27.3% | 3.88 | 27.48 |
| 3 | Token budget | 4.580 | 97.5 | 26.7% | 3.83 | 27.60 |
|  | Untranslated source |  |  |  | 1.35 | 16.46 |
<!-- end -->

BLEU and chrF go from 0 to 100, higher is better. They were calculated with sacreBLEU 2.6.0, and the exact settings are in `test.json`. The translations are greedy, and each one ends at the latest after twice the number of source tokens plus 10. About 0.5% to 1.4% of the translations of each model reach this limit. That was counted afterwards, on the translations themselves, which are not published.

### With the wrong source

<!-- control -->
| Repeat | Batches | Loss, wrong source | BLEU, wrong source | chrF, wrong source | BLEU gained by the right source, 95% | chrF gained by the right source, 95% |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Random | 5.903 | 0.17 | 18.31 | 3.46 to 3.86 | 9.42 to 9.98 |
| 1 | Length-aware | 5.890 | 0.12 | 18.10 | 3.43 to 3.85 | 9.09 to 9.66 |
| 1 | Token budget | 5.924 | 0.12 | 17.78 | 3.50 to 3.91 | 9.04 to 9.59 |
| 1 | Random, other dropout | 5.920 | 0.12 | 17.95 | 3.64 to 4.05 | 9.26 to 9.81 |
| 2 | Random | 5.860 | 0.12 | 18.09 | 3.55 to 3.96 | 9.33 to 9.84 |
| 2 | Length-aware | 5.867 | 0.11 | 17.73 | 3.51 to 3.91 | 9.23 to 9.82 |
| 2 | Token budget | 5.882 | 0.14 | 17.98 | 3.59 to 4.01 | 9.32 to 9.84 |
| 3 | Random | 5.922 | 0.16 | 18.38 | 3.42 to 3.85 | 9.26 to 9.80 |
| 3 | Length-aware | 5.818 | 0.20 | 17.80 | 3.47 to 3.92 | 9.39 to 9.96 |
| 3 | Token budget | 5.871 | 0.12 | 18.18 | 3.52 to 3.92 | 9.14 to 9.70 |
<!-- end -->

Each sentence gets the source of another one of almost the same length. The intervals come from 1,000 random draws of sentences. For all models, both intervals are far above 0: at least 3.42 in BLEU and 9.04 in chrF. So by the rule, **the models translate.** Without this control, a chrF of 28 would look better than it is, because German text without any relation to the source already gets 18.

### Compared with random batches

<!-- against -->
| Repeat | Batches | Loss | BLEU (95%) | chrF (95%) |
| --- | --- | --- | --- | --- |
| 1 | Length-aware | +0.017 | -0.06 (-0.25 to +0.11) | -0.53 (-0.73 to -0.33) |
| 1 | Token budget | +0.058 | +0.01 (-0.18 to +0.18) | -0.90 (-1.10 to -0.69) |
| 1 | Random, other dropout | +0.029 | +0.14 (-0.04 to +0.31) | -0.51 (-0.70 to -0.31) |
| 2 | Length-aware | -0.003 | -0.06 (-0.24 to +0.12) | -0.41 (-0.60 to -0.20) |
| 2 | Token budget | +0.022 | +0.08 (-0.11 to +0.25) | -0.10 (-0.30 to +0.09) |
| 3 | Length-aware | -0.104 | +0.09 (-0.11 to +0.27) | -0.44 (-0.64 to -0.24) |
| 3 | Token budget | -0.040 | +0.03 (-0.15 to +0.22) | -0.32 (-0.52 to -0.10) |
<!-- end -->

- **Loss and BLEU show no clear difference.** Every interval for BLEU contains 0. The lower validation loss of both strategies is not confirmed here: on the test part, the loss is lower in three comparisons and higher in three.
- **chrF is lower in all six comparisons,** and in five of them the interval does not contain 0. This is not proof of a disadvantage. The intervals only show how much depends on the choice of the sentences, not how much depends on chance in the training. Two runs with random batches differ by 0.51, and their interval does not contain 0 either. But a small disadvantage of sorted batches cannot be ruled out. The rules name no verdict for the test part, so there is none.

### BLEU of each book

<!-- authors -->
| Part | Book | Random | Length-aware | Token budget |
| --- | --- | --- | --- | --- |
| Validation | Carroll Lewis-Alice in wonderland | 6.49, 5.97, 6.43 | 6.25, 6.46, 6.42 | 6.45, 6.51, 6.43 |
| Validation | Poe Edgar Allan-Fall of the House of Usher | 3.17, 3.29, 3.28 | 3.60, 3.81, 3.41 | 3.66, 3.93, 3.41 |
| Test | Twain Mark-Tom Sawyer | 3.83, 3.87, 3.79 | 3.77, 3.81, 3.88 | 3.84, 3.95, 3.83 |
<!-- end -->

Three repeats. The books differ much more than the strategies.

## What turned out differently

- **The table that compares places, attention work and time was added afterwards.** It uses the same measurements.
- **The control for chance was too weak.** One pair of equal runs, compared at one point, says little. See [quality](#quality).
- **The main value of the time benchmark leaves out what the budget saves.** The rules chose the update from finished tensors. For small batches on the GPU, forming and moving them costs enough to decide between the two sorted strategies. The end-to-end values were planned as a side result, but they are the ones that agree with the training.
- **Returned memory changed the main value in the smallest class.** The rules count its time, because it belongs to a strategy. But in this class it happened far more often in the short benchmark than in the training ([returned memory](#returned-memory)).
- **The rules do not name the longest possible translation.** It is the same for all models ([test part](#test-part)).
- **The largest difference in the last ten epochs, and the time until the lowest loss of random batches,** were calculated afterwards from the saved values.

## Files

| File | Content |
|---|---|
| `lengths.npz` | Number of tokens on both sides of every training pair, without the text |
| `statistics.json` | The corpus, its split and the vocabulary in numbers |
| `padding.json` | Calculated: padding, attention work, group sizes, sorting, limit, new shapes |
| `latency.jsonl`, `latency_environment.json` | Every measurement of time, also the rejected one, with its conditions |
| `memory.json` | Every measurement of memory, with the highest value of each batch |
| `pilot.json` | The choice of the class and of the learning rate |
| `training.json`, `updates.csv` | The final trainings: every epoch and every update |
| `test.json` | The scores of the test part |
| `benchmark.csv` | Median values of time and memory, for a spreadsheet |
| `figures.json` | Checksums of the figures and of the files they were drawn from |
