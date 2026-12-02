# Classification report (test)

Accuracy: 96.00% (216/225).

| Class | Precision | Recall | F1 | Support | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| thumbs_up | 0.9333 | 0.9333 | 0.9333 | 15 | 1 | 1 |
| thumbs_down | 1.0000 | 1.0000 | 1.0000 | 15 | 0 | 0 |
| peace | 0.9375 | 1.0000 | 0.9677 | 15 | 1 | 0 |
| ok | 1.0000 | 1.0000 | 1.0000 | 15 | 0 | 0 |
| open_palm | 1.0000 | 1.0000 | 1.0000 | 15 | 0 | 0 |
| fist | 0.9333 | 0.9333 | 0.9333 | 15 | 1 | 1 |
| call | 0.9333 | 0.9333 | 0.9333 | 15 | 1 | 1 |
| four | 1.0000 | 0.7333 | 0.8462 | 15 | 0 | 4 |
| mute | 0.9375 | 1.0000 | 0.9677 | 15 | 1 | 0 |
| one | 1.0000 | 1.0000 | 1.0000 | 15 | 0 | 0 |
| rock | 1.0000 | 1.0000 | 1.0000 | 15 | 0 | 0 |
| three | 0.8333 | 1.0000 | 0.9091 | 15 | 3 | 0 |
| two_up | 1.0000 | 1.0000 | 1.0000 | 15 | 0 | 0 |
| grabbing | 1.0000 | 0.9333 | 0.9655 | 15 | 0 | 1 |
| point | 0.9333 | 0.9333 | 0.9333 | 15 | 1 | 1 |
| macro average | 0.9628 | 0.9600 | 0.9593 | 225 | | |
| weighted average | 0.9628 | 0.9600 | 0.9593 | 225 | | |

Matrix rows = true classes; columns = predicted classes.
Normalized matrix divides each row by its true support; absent rows remain zero.
Undefined precision/recall/F1 are zero; macro includes all configured classes.

## Error analysis

Errors: 9.

| True | Predicted | Count |
|---|---|---:|
| four | three | 3 |
| thumbs_up | call | 1 |
| fist | point | 1 |
| call | thumbs_up | 1 |
| four | mute | 1 |
| grabbing | peace | 1 |
| point | fist | 1 |

All mistakes are retained in errors.csv, ordered by descending confidence.
Image grids are examples; metrics use the entire test split.
Visual causes require manual review; confidence is not a correctness guarantee.
