# Classification report (test)

Accuracy: 85.33% (192/225).

| Class | Precision | Recall | F1 | Support | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| thumbs_up | 0.8750 | 0.9333 | 0.9032 | 15 | 2 | 1 |
| thumbs_down | 1.0000 | 0.9333 | 0.9655 | 15 | 0 | 1 |
| peace | 0.9167 | 0.7333 | 0.8148 | 15 | 1 | 4 |
| ok | 1.0000 | 0.6000 | 0.7500 | 15 | 0 | 6 |
| open_palm | 1.0000 | 1.0000 | 1.0000 | 15 | 0 | 0 |
| fist | 0.8750 | 0.9333 | 0.9032 | 15 | 2 | 1 |
| call | 0.8235 | 0.9333 | 0.8750 | 15 | 3 | 1 |
| four | 0.7143 | 0.6667 | 0.6897 | 15 | 4 | 5 |
| mute | 0.8333 | 1.0000 | 0.9091 | 15 | 3 | 0 |
| one | 0.7000 | 0.9333 | 0.8000 | 15 | 6 | 1 |
| rock | 1.0000 | 0.7333 | 0.8462 | 15 | 0 | 4 |
| three | 0.5500 | 0.7333 | 0.6286 | 15 | 9 | 4 |
| two_up | 0.9286 | 0.8667 | 0.8966 | 15 | 1 | 2 |
| grabbing | 1.0000 | 0.9333 | 0.9655 | 15 | 0 | 1 |
| point | 0.8667 | 0.8667 | 0.8667 | 15 | 2 | 2 |
| macro average | 0.8722 | 0.8533 | 0.8543 | 225 | | |
| weighted average | 0.8722 | 0.8533 | 0.8543 | 225 | | |

Matrix rows = true classes; columns = predicted classes.
Normalized matrix divides each row by its true support; absent rows remain zero.
Undefined precision/recall/F1 are zero; macro includes all configured classes.

## Error analysis

Errors: 33.

| True | Predicted | Count |
|---|---|---:|
| four | three | 4 |
| three | four | 3 |
| peace | one | 2 |
| peace | three | 2 |
| ok | three | 2 |
| rock | one | 2 |
| two_up | one | 2 |
| thumbs_up | call | 1 |
| thumbs_down | mute | 1 |
| ok | peace | 1 |
| ok | call | 1 |
| ok | four | 1 |
| ok | point | 1 |
| fist | point | 1 |
| call | thumbs_up | 1 |
| four | mute | 1 |
| one | fist | 1 |
| rock | three | 1 |
| rock | two_up | 1 |
| three | mute | 1 |
| grabbing | call | 1 |
| point | thumbs_up | 1 |
| point | fist | 1 |

All mistakes are retained in errors.csv, ordered by descending confidence.
Image grids are examples; metrics use the entire test split.
Visual causes require manual review; confidence is not a correctness guarantee.
