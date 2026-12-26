# Validation counts

EduceLab-Scrolls, PHerc.1667. See [methods and sources](../METHODS.md) for definitions and limits.

## Masked slabs held out

The first trial evaluated the original rule (Strict repair) without a neighborhood guard. [Later margin and confirmation tests](replication.md) determine the released rule. The actual gap and surface tables below use the released 128 px guard.

The test contains 184,549,376 voxels, 119,557,350 of them nonzero. There are 1,896,943 valid tiles and 986,641 empty tiles. The strict rule supplies 98,566,144 voxels including windowed zeros. Full-domain scores count abstentions as zero. Positive MAE uses nonzero target voxels. The last two columns use only the subset supplied by strict repair.

| Method | Nonzero precision | Nonzero recall | False tiles | Missed tiles | Gate error | MAE | Positive MAE | Seam error | Accepted positive MAE | Accepted gate errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Blank target | — | 0.00% | 0 | 1,896,943 | 15.54% | 35.944938 | 55.484802 | 27.972184 | 57.092361 | 25,853,649 |
| Original uint16 | 64.78% | 100.00% | 986,641 | 0 | 79.03% | 49.784668 | 33.397095 | 44.956123 | 32.980110 | 66,072,592 |
| High byte | 64.78% | 100.00% | 986,641 | 0 | 79.03% | 49.620126 | 33.244062 | 44.814263 | 32.831553 | 66,072,592 |
| Window only | 65.36% | 100.00% | 986,596 | 0 | 2.77% | 15.201222 | 0.000000 | 15.970674 | 0.000000 | 0 |
| Previous mask | 96.28% | 97.37% | 67,040 | 52,604 | 0.34% | 1.876418 | 1.167089 | 1.311222 | 0.000000 | 0 |
| Tile intersection | 97.95% | 94.65% | 35,844 | 106,528 | 0.42% | 2.174859 | 2.465381 | 1.162108 | 0.000000 | 0 |
| Local fit + strict mask | 100.00% | 81.44% | 0 | 356,874 | 1.53% | 5.824752 | 8.991117 | 3.945910 | 0.000721 | 94 |
| Strict repair | 100.00% | 81.44% | 0 | 356,874 | 1.53% | 5.824371 | 8.990530 | 3.945526 | 0.000000 | 0 |

## Every hidden slab

Each slab contains four 128 × 128 columns. Byte differences use the strict acceptance region. The negative control column shows the smallest mismatch rate among all alternative shifts and axis changes on accepted flanks.

| Scan (µm) | Z start | Depth | Columns accepted | Voxels supplied | Strict byte differences | Fit byte differences | Nonzero recall | False tiles, strict | False tiles, intersection | Negative control |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7.91 | 2558 | 384 | 2 | 12,582,912 | 0 | 5,719 | 62.37% | 0 | 0 | 89.21% |
| 7.91 | 3198 | 384 | 3 | 18,874,368 | 0 | 17,939 | 91.94% | 0 | 5,956 | 90.21% |
| 7.91 | 5374 | 384 | 2 | 12,582,912 | 0 | 9,545 | 76.68% | 0 | 0 | 92.59% |
| 7.91 | 6526 | 384 | 2 | 12,582,912 | 0 | 13,273 | 94.61% | 0 | 0 | 90.58% |
| 3.24 | 4220 | 512 | 2 | 16,777,216 | 0 | 7,242 | 74.44% | 0 | 16,040 | 94.85% |
| 3.24 | 7676 | 384 | 2 | 12,582,912 | 0 | 9,156 | 87.31% | 0 | 8,920 | 88.55% |
| 3.24 | 13564 | 128 | 2 | 4,194,304 | 0 | 2,648 | 90.75% | 0 | 0 | 95.48% |
| 3.24 | 17148 | 256 | 2 | 8,388,608 | 0 | 4,869 | 93.10% | 0 | 4,928 | 94.99% |

## Actual gaps at the center

Each span is half-open. All offered planes were empty in the masked input. A change in the proxy gate between original and repair is a disagreement, with no masked ground truth in these gaps.

| Scan (µm) | Z range | Empty planes | Donor voxels | Nonzero output | Changed flank bytes | Gate disagreements |
|---|---:|---:|---:|---:|---:|---:|
| 7.91 | 4222–4606 | 384 | 6,291,456 | 6,256,519 | 0 | 4,635,244 |
| 3.24 | 1788–2300 | 512 | 8,388,608 | 8,112,209 | 0 | 4,904,379 |
| 3.24 | 2428–2812 | 384 | 6,291,456 | 6,169,571 | 0 | 4,456,328 |
| 3.24 | 11132–11260 | 128 | 2,097,152 | 2,065,015 | 0 | 1,655,340 |
| 3.24 | 19324–19580 | 256 | 4,194,304 | 4,171,424 | 0 | 3,344,321 |

## Surface queries

Profile counts require valid aligned tiles in all nine planes. The last column is a separate intensity proxy. Real rows have no reference gate. Control rows use intact masked data as the reference.

| Native segment | Test | Z | Selected / available | Masked profiles | Original profiles | Window profiles | Repair profiles | Nonzero centers after repair | Gate errors, original / window / repair |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20231210132040 | Gap | 4414 | 692 / 2,114 | 0 | 692 | 692 | 692 | 685 | — |
| 20240304141531 | Gap | 4414 | 890 / 4,636 | 0 | 890 | 890 | 890 | 890 | — |
| 20240304144031 | Gap | 4414 | 866 / 5,808 | 0 | 866 | 866 | 866 | 859 | — |
| 20240304161941 | Gap | 4414 | 859 / 6,054 | 0 | 859 | 859 | 792 | 782 | — |
| 20231122192640 | Gap | 2755 | 476 / 7,686 | 0 | 476 | 476 | 476 | 454 | — |
| 20231111135340 | Gap | 11196 | 483 / 8,851 | 0 | 483 | 483 | 483 | 460 | — |
| 20231210132040 | Control | 3390 | 652 / 2,114 | 652 | 652 | 652 | 652 | 649 | 183 / 0 / 0 |
| 20240304141531 | Control | 3390 | 913 / 4,636 | 913 | 913 | 913 | 913 | 907 | 130 / 0 / 0 |
| 20240304144031 | Control | 3390 | 786 / 5,808 | 786 | 786 | 786 | 786 | 781 | 116 / 0 / 0 |
| 20240304161941 | Control | 3390 | 914 / 6,054 | 914 | 914 | 914 | 914 | 903 | 197 / 0 / 0 |
| 20231122192640 | Control | 4412 | 480 / 7,686 | 480 | 480 | 480 | 480 | 452 | 266 / 0 / 0 |
| 20231111135340 | Control | 10172 | 531 / 8,851 | 531 | 531 | 531 | 531 | 511 | 148 / 0 / 0 |
