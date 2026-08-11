# CAMUS hard3 mean Dice drop explanation

This report explains, in plain terms, why the current Hybrid variants reduce mean Dice compared with the original MedSAM2 baseline.

## One-sentence finding

The main CAMUS loss is not because MedSAM2 output suddenly becomes bad; it is because the naive Hybrid policy blocks MedSAM2 memory on many Yellow frames, and aggressive relocation adds false-positive replacements, especially on myocardium.

## naive_yellow_memory_block

- Frames compared: `402`
- Mean Dice delta vs MedSAM2: `-0.000616`
- Total delta over all frames: `-0.2477`
- Worse frames: `84`, negative contribution `-1.4815`
- Better frames: `51`, positive offset `+1.2338`

### By structure

| group | total delta | mean delta | worse / total |
|---|---:|---:|---:|
| lv | -0.3150 | -0.002351 | 25/134 |
| la | +0.0242 | +0.000181 | 0/134 |
| myocardium | +0.0431 | +0.000322 | 59/134 |

### By patient

| group | total delta | mean delta | worse / total |
|---|---:|---:|---:|
| patient0189 | -0.9587 | -0.007263 | 46/132 |
| patient0194 | -0.1324 | -0.001003 | 25/132 |
| patient0191 | +0.8435 | +0.006112 | 13/138 |

### By view + structure

| group | total delta | mean delta | worse / total |
|---|---:|---:|---:|
| 2CH / myocardium | -0.8888 | -0.014571 | 37/61 |
| 2CH / lv | -0.1604 | -0.002629 | 7/61 |
| 4CH / lv | -0.1547 | -0.002119 | 18/73 |
| 4CH / la | +0.0000 | +0.000000 | 0/73 |
| 2CH / la | +0.0242 | +0.000397 | 0/61 |
| 4CH / myocardium | +0.9319 | +0.012766 | 22/73 |

### Longest continuous harmed runs

| case | frames | len | avg delta | worst | first gate | first memory_written | intuitive cause |
|---|---:|---:|---:|---:|---|---|---|
| patient0189 patient0189_2CH myocardium | 5-21 | 17 | -0.0409 | -0.0844 | yellow | False | memory chain changed after Yellow block |
| patient0189 patient0189_4CH lv | 10-23 | 14 | -0.0072 | -0.0221 | green | True | small rollout difference / later propagation change |
| patient0191 patient0191_2CH myocardium | 8-19 | 12 | -0.0144 | -0.0338 | yellow | False | memory chain changed after Yellow block |
| patient0194 patient0194_4CH myocardium | 13-23 | 11 | -0.0036 | -0.0174 | green | True | small rollout difference / later propagation change |
| patient0194 patient0194_2CH myocardium | 15-21 | 7 | -0.0057 | -0.0130 | yellow | False | memory chain changed after Yellow block |
| patient0189 patient0189_4CH myocardium | 19-23 | 5 | -0.0320 | -0.0401 | yellow | False | memory chain changed after Yellow block |

### Worst individual frames

| case | frame | MedSAM2 | Hybrid | delta | gate | selected | memory | reason |
|---|---:|---:|---:|---:|---|---|---|---|
| patient0189 2CH myocardium | 21 | 0.8158 | 0.7314 | -0.0844 | yellow | medsam2 | False | assistant_disagreement |
| patient0189 2CH myocardium | 20 | 0.8254 | 0.7456 | -0.0798 | yellow | medsam2 | False | assistant_disagreement |
| patient0189 2CH lv | 21 | 0.8934 | 0.8233 | -0.0701 | yellow | medsam2 | False | assistant_disagreement |
| patient0189 2CH myocardium | 19 | 0.8311 | 0.7621 | -0.0690 | yellow | medsam2 | False | assistant_disagreement |
| patient0189 2CH myocardium | 18 | 0.8376 | 0.7729 | -0.0646 | yellow | medsam2 | False | assistant_disagreement |
| patient0189 2CH myocardium | 16 | 0.8570 | 0.7986 | -0.0585 | yellow | medsam2 | False | assistant_disagreement |
| patient0189 2CH myocardium | 17 | 0.8471 | 0.7894 | -0.0577 | yellow | medsam2 | False | assistant_disagreement |
| patient0189 2CH myocardium | 15 | 0.8640 | 0.8113 | -0.0527 | yellow | medsam2 | False | assistant_disagreement |

## aggressive_relocation

- Frames compared: `402`
- Mean Dice delta vs MedSAM2: `-0.007358`
- Total delta over all frames: `-2.9581`
- Worse frames: `90`, negative contribution `-5.0853`
- Better frames: `45`, positive offset `+2.1272`

### By structure

| group | total delta | mean delta | worse / total |
|---|---:|---:|---:|
| myocardium | -2.6673 | -0.019905 | 65/134 |
| lv | -0.3150 | -0.002351 | 25/134 |
| la | +0.0242 | +0.000181 | 0/134 |

### By patient

| group | total delta | mean delta | worse / total |
|---|---:|---:|---:|
| patient0189 | -3.9911 | -0.030236 | 52/132 |
| patient0194 | -0.1324 | -0.001003 | 25/132 |
| patient0191 | +1.1654 | +0.008445 | 13/138 |

### By view + structure

| group | total delta | mean delta | worse / total |
|---|---:|---:|---:|
| 2CH / myocardium | -1.6196 | -0.026550 | 37/61 |
| 4CH / myocardium | -1.0477 | -0.014352 | 28/73 |
| 2CH / lv | -0.1604 | -0.002629 | 7/61 |
| 4CH / lv | -0.1547 | -0.002119 | 18/73 |
| 4CH / la | +0.0000 | +0.000000 | 0/73 |
| 2CH / la | +0.0242 | +0.000397 | 0/61 |

### Longest continuous harmed runs

| case | frames | len | avg delta | worst | first gate | first memory_written | intuitive cause |
|---|---:|---:|---:|---:|---|---|---|
| patient0189 patient0189_2CH myocardium | 5-21 | 17 | -0.0409 | -0.0844 | yellow | False | memory chain changed after Yellow block |
| patient0189 patient0189_4CH myocardium | 10-23 | 14 | -0.2202 | -0.3308 | yellow | False | relocation false positive plus propagation chain |
| patient0189 patient0189_4CH lv | 10-23 | 14 | -0.0072 | -0.0221 | green | True | small rollout difference / later propagation change |
| patient0191 patient0191_2CH myocardium | 8-19 | 12 | -0.0752 | -0.1219 | yellow | False | relocation false positive plus propagation chain |
| patient0194 patient0194_4CH myocardium | 13-23 | 11 | -0.0036 | -0.0174 | green | True | small rollout difference / later propagation change |
| patient0194 patient0194_2CH myocardium | 15-21 | 7 | -0.0057 | -0.0130 | yellow | False | memory chain changed after Yellow block |

### Worst individual frames

| case | frame | MedSAM2 | Hybrid | delta | gate | selected | memory | reason |
|---|---:|---:|---:|---:|---|---|---|---|
| patient0189 4CH myocardium | 23 | 0.7199 | 0.3890 | -0.3308 | yellow | relocated_stable | False | assistant_disagreement |
| patient0189 4CH myocardium | 22 | 0.7240 | 0.4129 | -0.3111 | yellow | relocated_stable | False | assistant_disagreement |
| patient0189 4CH myocardium | 21 | 0.7376 | 0.4371 | -0.3004 | yellow | relocated_stable | False | assistant_disagreement |
| patient0189 4CH myocardium | 20 | 0.7462 | 0.4616 | -0.2846 | yellow | relocated_stable | False | assistant_disagreement |
| patient0189 4CH myocardium | 19 | 0.7553 | 0.4870 | -0.2683 | yellow | relocated_stable | False | assistant_disagreement |
| patient0189 4CH myocardium | 18 | 0.7655 | 0.5109 | -0.2546 | yellow | relocated_stable | False | assistant_disagreement |
| patient0189 4CH myocardium | 17 | 0.7739 | 0.5370 | -0.2369 | yellow | relocated_stable | False | assistant_disagreement |
| patient0189 4CH myocardium | 16 | 0.7756 | 0.5635 | -0.2121 | yellow | relocated_stable | False | assistant_disagreement |

## memory_all_control

- Frames compared: `402`
- Mean Dice delta vs MedSAM2: `+0.000000`
- Total delta over all frames: `+0.0000`
- Worse frames: `0`, negative contribution `+0.0000`
- Better frames: `0`, positive offset `+0.0000`

### By structure

| group | total delta | mean delta | worse / total |
|---|---:|---:|---:|
| la | +0.0000 | +0.000000 | 0/134 |
| lv | +0.0000 | +0.000000 | 0/134 |
| myocardium | +0.0000 | +0.000000 | 0/134 |

### By patient

| group | total delta | mean delta | worse / total |
|---|---:|---:|---:|
| patient0189 | +0.0000 | +0.000000 | 0/132 |
| patient0191 | +0.0000 | +0.000000 | 0/138 |
| patient0194 | +0.0000 | +0.000000 | 0/132 |

### By view + structure

| group | total delta | mean delta | worse / total |
|---|---:|---:|---:|
| 2CH / la | +0.0000 | +0.000000 | 0/61 |
| 2CH / lv | +0.0000 | +0.000000 | 0/61 |
| 2CH / myocardium | +0.0000 | +0.000000 | 0/61 |
| 4CH / la | +0.0000 | +0.000000 | 0/73 |
| 4CH / lv | +0.0000 | +0.000000 | 0/73 |
| 4CH / myocardium | +0.0000 | +0.000000 | 0/73 |

### Longest continuous harmed runs

| case | frames | len | avg delta | worst | first gate | first memory_written | intuitive cause |
|---|---:|---:|---:|---:|---|---|---|

### Worst individual frames

| case | frame | MedSAM2 | Hybrid | delta | gate | selected | memory | reason |
|---|---:|---:|---:|---:|---|---|---|---|
| patient0189 2CH la | 1 | 0.9945 | 0.9945 | +0.0000 | green | medsam2 | True | stable |
| patient0189 2CH la | 2 | 0.9886 | 0.9886 | +0.0000 | green | medsam2 | True | stable |
| patient0189 2CH la | 3 | 0.9820 | 0.9820 | +0.0000 | green | medsam2 | True | stable |
| patient0189 2CH la | 4 | 0.9757 | 0.9757 | +0.0000 | green | medsam2 | True | stable |
| patient0189 2CH la | 5 | 0.9712 | 0.9712 | +0.0000 | green | medsam2 | True | stable |
| patient0189 2CH la | 6 | 0.9635 | 0.9635 | +0.0000 | green | medsam2 | True | stable |
| patient0189 2CH la | 7 | 0.9585 | 0.9585 | +0.0000 | green | medsam2 | True | stable |
| patient0189 2CH la | 8 | 0.9560 | 0.9560 | +0.0000 | green | medsam2 | True | stable |

## Plain interpretation

1. `naive_yellow_memory_block` loses a very small amount on average, but the loss is systematic in long Yellow segments. The clearest example is `patient0189 2CH myocardium frames 5-21`: the first frame is Yellow and not written to memory, so later MedSAM2 propagation follows a different path.
2. `aggressive_relocation` is worse because it additionally replaces MedSAM2 with relocated historical masks. This creates false positives, mainly on myocardium, where ring-like topology makes a shifted old mask look plausible but anatomically wrong.
3. `memory_all_control` returns exactly to MedSAM2-level metrics. This is the cleanest evidence that the original CAMUS drop comes from over-aggressive memory blocking, not from the gate observation itself.

## Direct improvement suggested by this analysis

Use observational Yellow for assistant-disagreement-only frames: record them as risky, but still write MedSAM2 memory. Only block memory for stronger temporal/shape instability or Red frames.