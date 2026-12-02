# Classification report (test)

Accuracy: 89.33% (201/225).

| Class | Precision | Recall | F1 | Support | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| thumbs_up | 0.8235 | 0.9333 | 0.8750 | 15 | 3 | 1 |
| thumbs_down | 1.0000 | 1.0000 | 1.0000 | 15 | 0 | 0 |
| peace | 1.0000 | 0.8667 | 0.9286 | 15 | 0 | 2 |
| ok | 1.0000 | 0.8667 | 0.9286 | 15 | 0 | 2 |
| open_palm | 1.0000 | 1.0000 | 1.0000 | 15 | 0 | 0 |
| fist | 0.8667 | 0.8667 | 0.8667 | 15 | 2 | 2 |
| call | 0.8667 | 0.8667 | 0.8667 | 15 | 2 | 2 |
| four | 0.9091 | 0.6667 | 0.7692 | 15 | 1 | 5 |
| mute | 0.8824 | 1.0000 | 0.9375 | 15 | 2 | 0 |
| one | 1.0000 | 0.9333 | 0.9655 | 15 | 0 | 1 |
| rock | 0.9231 | 0.8000 | 0.8571 | 15 | 1 | 3 |
| three | 0.6000 | 0.8000 | 0.6857 | 15 | 8 | 3 |
| two_up | 0.8333 | 1.0000 | 0.9091 | 15 | 3 | 0 |
| grabbing | 1.0000 | 0.9333 | 0.9655 | 15 | 0 | 1 |
| point | 0.8667 | 0.8667 | 0.8667 | 15 | 2 | 2 |
| macro average | 0.9048 | 0.8933 | 0.8948 | 225 | | |
| weighted average | 0.9048 | 0.8933 | 0.8948 | 225 | | |

Matrix rows = true classes; columns = predicted classes.
Normalized matrix divides each row by its true support; absent rows remain zero.
Undefined precision/recall/F1 are zero; macro includes all configured classes.

## Error analysis

Errors: 24.

| True | Predicted | Count |
|---|---|---:|
| four | three | 4 |
| ok | three | 2 |
| fist | point | 2 |
| call | thumbs_up | 2 |
| rock | two_up | 2 |
| thumbs_up | call | 1 |
| peace | rock | 1 |
| peace | three | 1 |
| four | mute | 1 |
| one | fist | 1 |
| rock | three | 1 |
| three | four | 1 |
| three | mute | 1 |
| three | two_up | 1 |
| grabbing | call | 1 |
| point | thumbs_up | 1 |
| point | fist | 1 |

All mistakes are retained in errors.csv, ordered by descending confidence.
Image grids are examples; metrics use the entire test split.
Visual causes require manual review; confidence is not a correctness guarantee.
