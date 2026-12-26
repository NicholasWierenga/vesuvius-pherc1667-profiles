# Edge checks and confirmation

EduceLab-Scrolls · [Protocol and interpretation](../REPLICATION.md). The crop commands use the 128 px guard. Errors compare supplied bytes only. Recall counts exact nonzero matches out of all positive targets. The last column includes omissions as zeros. Full per-column counts are in each linked JSON.

## Margin test

[8 slabs](margins.json) · 80 columns · 461,373,440 voxels · 318,225,663 positives · 2,114,398 empty tiles.

Direct uint16 gave 2,114,398 false tiles and 344,561,354 full-domain threshold differences.

| Method | Supplied | Byte errors | False tiles | Exact positives | Recall | Accepted gate errors | Full gate errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Window only | 461,373,440 | 136,260,142 | 2,114,336 | 318,225,663 | 100.00% | 22,715,392 | 22,715,392 |
| Previous mask | 304,570,368 | 37,990,979 | 573,936 | 261,429,634 | 82.15% | 3,910,332 | 20,016,518 |
| Tile intersection | 257,073,152 | 10,345,095 | 156,288 | 241,722,318 | 75.96% | 1,003,658 | 20,488,914 |
| All tiles occupied | 167,772,160 | 206,146 | 2,900 | 163,754,684 | 51.46% | 20,832 | 36,906,459 |
| Flanks equal | 167,772,160 | 206,146 | 2,900 | 163,754,684 | 51.46% | 20,832 | 36,906,459 |
| Eroded occupancy | 179,838,976 | 1,830,979 | 28,292 | 173,984,571 | 54.67% | 157,326 | 34,639,426 |
| First rule | 167,772,160 | 206,146 | 2,900 | 163,754,684 | 51.46% | 20,832 | 36,906,459 |
| Partial extension | 179,225,024 | 1,830,979 | 28,292 | 173,439,713 | 54.50% | 157,326 | 34,812,469 |
| Adjacent active | 167,723,008 | 192,962 | 2,716 | 163,718,814 | 51.45% | 20,829 | 36,911,185 |
| Adjacent equal | 167,649,280 | 192,962 | 2,716 | 163,645,480 | 51.42% | 20,829 | 36,924,455 |
| 8 px guard | 167,452,672 | 176,066 | 2,504 | 163,466,625 | 51.37% | 20,801 | 36,958,656 |
| Partial + 8 px | 178,905,536 | 1,800,899 | 27,896 | 173,151,654 | 54.41% | 157,295 | 34,864,666 |
| 64 px guard | 142,835,712 | 21,008 | 336 | 139,326,447 | 43.78% | 7,789 | 43,808,470 |
| Partial + 64 px | 150,804,096 | 540,620 | 8,456 | 146,672,382 | 46.09% | 51,379 | 42,193,792 |
| 128 px guard | 97,058,816 | 0 | 0 | 94,594,169 | 29.73% | 0 | 56,554,132 |
| Partial + 128 px | 97,058,816 | 0 | 0 | 94,594,169 | 29.73% | 0 | 56,554,132 |

| µm | Z start | Depth | Errors, first rule | Errors, 64 px | Errors, 128 px | Supplied, 128 px | Recall, 128 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7.91 | 1790 | 384 | 0 | 0 | 0 | 0 | 0.00% |
| 7.91 | 4862 | 384 | 2,112 | 0 | 0 | 12,754,944 | 31.25% |
| 7.91 | 5886 | 384 | 192 | 0 | 0 | 6,709,248 | 19.47% |
| 7.91 | 8446 | 384 | 88,896 | 0 | 0 | 12,582,912 | 29.58% |
| 3.24 | 5372 | 512 | 0 | 0 | 0 | 36,601,856 | 50.79% |
| 3.24 | 8700 | 384 | 114,946 | 21,008 | 0 | 13,959,168 | 24.03% |
| 3.24 | 12412 | 128 | 0 | 0 | 0 | 4,685,824 | 32.81% |
| 3.24 | 17916 | 256 | 0 | 0 | 0 | 9,764,864 | 34.10% |

## Fresh confirmation

[6 slabs](confirm.json) · 30 columns · 167,772,160 voxels · 127,067,642 positives · 584,855 empty tiles.

Direct uint16 gave 584,855 false tiles and 117,440,118 full-domain threshold differences.

| Method | Supplied | Byte errors | False tiles | Exact positives | Recall | Accepted gate errors | Full gate errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Window only | 167,772,160 | 37,549,961 | 584,776 | 127,067,642 | 100.00% | 4,663,411 | 4,663,411 |
| Previous mask | 134,168,576 | 5,226,380 | 79,852 | 125,883,400 | 99.07% | 709,892 | 1,035,384 |
| Tile intersection | 128,925,696 | 3,289,789 | 51,064 | 122,626,963 | 96.51% | 263,716 | 1,943,948 |
| All tiles occupied | 113,246,208 | 0 | 0 | 110,539,884 | 86.99% | 0 | 5,373,852 |
| Flanks equal | 113,246,208 | 0 | 0 | 110,539,884 | 86.99% | 0 | 5,373,852 |
| Eroded occupancy | 119,218,176 | 879,503 | 13,744 | 115,531,806 | 90.92% | 70,177 | 4,110,758 |
| First rule | 113,246,208 | 0 | 0 | 110,539,884 | 86.99% | 0 | 5,373,852 |
| Partial extension | 118,633,280 | 879,503 | 13,744 | 114,986,067 | 90.49% | 70,177 | 4,267,713 |
| Adjacent active | 113,246,208 | 0 | 0 | 110,539,884 | 86.99% | 0 | 5,373,852 |
| Adjacent equal | 113,246,208 | 0 | 0 | 110,539,884 | 86.99% | 0 | 5,373,852 |
| 8 px guard | 113,246,208 | 0 | 0 | 110,539,884 | 86.99% | 0 | 5,373,852 |
| Partial + 8 px | 118,633,280 | 879,503 | 13,744 | 114,986,067 | 90.49% | 70,177 | 4,267,713 |
| 64 px guard | 110,911,488 | 0 | 0 | 108,267,043 | 85.20% | 0 | 5,858,480 |
| Partial + 64 px | 114,010,816 | 460,230 | 7,192 | 110,878,317 | 87.26% | 36,767 | 5,300,251 |
| 128 px guard | 102,825,984 | 0 | 0 | 100,378,110 | 79.00% | 0 | 7,767,452 |
| Partial + 128 px | 102,825,984 | 0 | 0 | 100,378,110 | 79.00% | 0 | 7,767,452 |

| µm | Z start | Depth | Errors, first rule | Errors, 64 px | Errors, 128 px | Supplied, 128 px | Recall, 128 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7.91 | 7166 | 384 | 0 | 0 | 0 | 18,677,760 | 93.11% |
| 7.91 | 8958 | 384 | 0 | 0 | 0 | 6,561,792 | 28.04% |
| 3.24 | 6268 | 512 | 0 | 0 | 0 | 33,554,432 | 87.65% |
| 3.24 | 16252 | 256 | 0 | 0 | 0 | 12,582,912 | 100.00% |
| 3.24 | 11644 | 128 | 0 | 0 | 0 | 8,445,952 | 79.89% |
| 3.24 | 19964 | 384 | 0 | 0 | 0 | 23,003,136 | 91.43% |

## Short post-hoc stress case

[1 slabs](stress.json) · 1 columns · 2,097,152 voxels · 2,085,289 positives · 8 empty tiles.

Direct uint16 gave 8 false tiles and 1,802,445 full-domain threshold differences.

| Method | Supplied | Byte errors | False tiles | Exact positives | Recall | Accepted gate errors | Full gate errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Window only | 2,097,152 | 1,152 | 8 | 2,085,289 | 100.00% | 1 | 1 |
| Previous mask | 2,097,152 | 1,152 | 8 | 2,085,289 | 100.00% | 1 | 1 |
| Tile intersection | 2,097,152 | 1,152 | 8 | 2,085,289 | 100.00% | 1 | 1 |
| All tiles occupied | 2,097,152 | 1,152 | 8 | 2,085,289 | 100.00% | 1 | 1 |
| Flanks equal | 2,097,152 | 1,152 | 8 | 2,085,289 | 100.00% | 1 | 1 |
| Eroded occupancy | 2,097,152 | 1,152 | 8 | 2,085,289 | 100.00% | 1 | 1 |
| First rule | 2,097,152 | 1,152 | 8 | 2,085,289 | 100.00% | 1 | 1 |
| Partial extension | 2,097,152 | 1,152 | 8 | 2,085,289 | 100.00% | 1 | 1 |
| Adjacent active | 2,080,768 | 128 | 0 | 2,069,929 | 99.26% | 0 | 28 |
| Adjacent equal | 2,072,576 | 0 | 0 | 2,061,865 | 98.88% | 0 | 39 |
| 8 px guard | 2,056,192 | 0 | 0 | 2,045,481 | 98.09% | 0 | 54 |
| Partial + 8 px | 2,056,192 | 0 | 0 | 2,045,481 | 98.09% | 0 | 54 |
| 64 px guard | 974,848 | 0 | 0 | 964,166 | 46.24% | 0 | 1,911 |
| Partial + 64 px | 974,848 | 0 | 0 | 964,166 | 46.24% | 0 | 1,911 |
| 128 px guard | 0 | 0 | 0 | 0 | 0.00% | 0 | 222,127 |
| Partial + 128 px | 0 | 0 | 0 | 0 | 0.00% | 0 | 222,127 |

| µm | Z start | Depth | Errors, first rule | Errors, 64 px | Errors, 128 px | Supplied, 128 px | Recall, 128 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7.91 | 2618 | 128 | 1,152 | 0 | 0 | 0 | 0.00% |

## First trial, additional comparisons

[8 slabs](extra.json) · 32 columns · 184,549,376 voxels · 119,557,350 positives · 986,641 empty tiles.

Direct uint16 gave 986,641 false tiles and 145,840,765 full-domain threshold differences.

| Method | Supplied | Byte errors | False tiles | Exact positives | Recall | Accepted gate errors | Full gate errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Window only | 184,549,376 | 63,365,974 | 986,596 | 119,557,350 | 100.00% | 5,106,742 | 5,106,742 |
| Previous mask | 122,331,136 | 4,496,649 | 67,040 | 116,410,868 | 97.37% | 504,995 | 627,283 |
| Tile intersection | 116,883,456 | 2,367,682 | 35,844 | 113,166,692 | 94.65% | 133,878 | 777,095 |
| All tiles occupied | 98,566,144 | 0 | 0 | 97,363,846 | 81.44% | 0 | 2,830,419 |
| Flanks equal | 98,566,144 | 0 | 0 | 97,363,846 | 81.44% | 0 | 2,830,419 |
| Eroded occupancy | 102,047,744 | 0 | 0 | 100,791,184 | 84.30% | 0 | 2,084,193 |
| First rule | 98,566,144 | 0 | 0 | 97,363,846 | 81.44% | 0 | 2,830,419 |
| Partial extension | 101,930,368 | 0 | 0 | 100,696,862 | 84.22% | 0 | 2,110,068 |
