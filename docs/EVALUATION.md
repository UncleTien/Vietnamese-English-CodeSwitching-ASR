# Evaluation protocol and aggregate results

[Research overview](../README.md) · [Reproducibility](REPRODUCIBILITY.md)

## Evaluation sets

| Purpose | Set | Cohort and use |
| --- | --- | --- |
| Development | CodeSwitch_OM validation | 1,436 clips and 1,419 eligible strict keyword occurrences. Used for G3 method screening and G4 selection. |
| Vietnamese development | FLEURS `vi_vn` dev | 361 clips from 149 sentences. Used for G4 retention decisions. |
| Held-out confirmation | CodeSwitch_OM internal test | 4,577 clips from 301 channels, spanning 10.87 hours and 4,349 eligible keyword occurrences. Audio remained held out through development. Transcripts passed through dataset preparation before the run. |
| Vietnamese confirmation | FLEURS `vi_vn` test | 857 clips covering 347 sentences. Reference audio was read Vietnamese. |
| External benchmark | Gipbench C1 | 1,260 clips from education, finance, public administration, and technology. Main scores weight the four domains equally. |
| External benchmark | Gipbench C0 | 658 clips from the ViMedCSS hard set. Main scores pool utterances. |
| E6 confirmation | CodeSwitch_OM unused validation channels | 1,258 audio-verified clips. The frozen rare endpoint has support from 321 occurrences across 102 channels. |
| E6 Vietnamese control | FLEURS `vi_vn` train | 2,990 audio-verified clips held for evaluation only in this study. Four candidates were removed for reference provenance discrepancies before model scoring. |

G5 excluded 29 clips for severe clipping and 11 for detected train–test near-duplication before the primary analysis. Candidate weights, scoring rules, and the sequence of tests were frozen before test decoding. The scorer ran after all 12 model-by-dataset hypotheses were frozen. A float-audio reading bug was caught and corrected before decoding. The correction invalidated an older duplicate-check implementation and left previously reported FLEURS dev WER unchanged. The corrected check found zero exact audio matches between FLEURS dev and the CodeSwitch_OM training pool.

## Metric definitions

- **WER and CER** are `(substitutions + deletions + insertions) / reference units` using words and characters, respectively. Values in the tables are percentages.
- **Strict English keyword recall** counts exact boundary-aware matches among labeled keyword occurrences present in the normalized reference. Matching is capped at the eligible occurrence count for each target. The accompanying normalized version permits predefined formatting variants. These metrics cover the annotated targets.
- **Keyword false-positive proxy (KFP)** sums excess strict hits against the reference for a frozen vocabulary of 1,922 training keyword types and divides by the total number of reference tokens. This proxy measures insertions relative to machine references and covers vocabulary members only.
- **Vietnamese retention** compares model WER with A0 WER on the same FLEURS split. The non-inferiority margin is **+0.50 percentage points**. A paired upper confidence limit below the margin is required for the inferential claim.
- **Gipbench CS-WER** measures edit errors attributed to marked English spans. Adjacent insertions can push this metric above 100%. **N-WER** measures errors outside those spans. **Term recall** uses the benchmark's marked English spans and has a different denominator from strict CodeSwitch_OM keyword recall.

## Development results

The G3 rows use one seed and the last checkpoint from a common four-epoch budget. E2b and E3 are G4 rows, measured on the same development sets and shown here to explain selection.

| Configuration | Stage | CodeSwitch_OM WER ↓ | CER ↓ | Strict keyword recall ↑ | FLEURS dev WER ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| A0 pretrained | G2/G3 baseline | 13.87 | 10.39 | 21.42 | 6.73 |
| Full FT | G3 | 10.83 | 7.42 | 61.87 | 10.46 |
| Partial FT | G3 | 12.16 | 8.50 | 38.83 | 9.14 |
| LoRA | G3 | 12.27 | 8.43 | 31.29 | 6.97 |
| CSSVD-inspired | G3 | 11.79 | 7.92 | 37.63 | 7.12 |
| Full FT, lower LR | G3 supplementary | 11.03 | 7.49 | 43.20 | 7.62 |
| Full FT + KBS | G3 | 10.61 | 7.26 | 63.07 | 10.36 |
| CSSVD-inspired + KBS | G3 | 11.64 | 7.70 | 38.55 | 7.09 |
| E2b, epoch 3 | G4 | 10.80 | 7.15 | 56.31 | 8.29 |
| **E3, interpolation at α = 0.50** | **G4 selected** | **11.21** | **7.51** | **41.86** | **6.98** |

![Strict keyword recall on CodeSwitch_OM validation by fine-tuning strategy](figures/fine-tuning-strategies.svg)

The high-recall G3 configurations incurred the largest regressions on Vietnamese dev WER. LoRA, CSSVD-inspired, and CSSVD-inspired + KBS met the three G3 point criteria. CSSVD-inspired fine-tuning had **38.08 ± 0.39%** mean strict recall over three seeds, compared with **31.01 ± 0.88%** for LoRA and **38.10 ± 0.40%** for CSSVD-inspired + KBS. The adapter initialization was shared across the three seeds. The sampling effect for CSSVD-inspired varied from **+0.92 to −0.56 points**, with no statistically clear recall gain.

E3 was selected from the G4 candidate process using the predefined screening rule. In the fixed-candidate dev bootstrap, E3 was selected again on approximately **79%** of resamples. Estimated selection optimism was approximately **0.40 points** versus A0 and **0.33 points** versus CSSVD-inspired + KBS. This analysis held the 33 candidates fixed, so it does not quantify the full effects of training and candidate generation.

## Held-out test and Vietnamese retention

| Configuration | Strict hits / 4,349 | Strict recall ↑ | CodeSwitch_OM WER ↓ | CER ↓ | KFP ↓ | FLEURS test WER ↓ | FLEURS test CER ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 pretrained | 984 | 22.63 | 13.99 | 10.34 | 0.190 | 7.92 | 5.80 |
| **E3** | **1,757** | **40.40** | **11.38** | **7.53** | **0.234** | **8.04** | **5.91** |
| E1 | 1,709 | 39.30 | 11.52 | 7.60 | 0.244 | 8.34 | 6.04 |
| CSSVD-inspired + KBS | 1,625 | 37.36 | 11.81 | 7.91 | 0.244 | 8.22 | 6.14 |
| CSSVD-inspired | 1,634 | 37.57 | 11.99 | 8.01 | 0.240 | 8.23 | 6.11 |
| Full FT, lower LR | 1,833 | 42.15 | 11.28 | 7.59 | 0.269 | 8.70 | 6.63 |

![CodeSwitch_OM held-out WER and CER for all six evaluated configurations](figures/wer-cer.svg)

| Confirmatory comparison | Paired recall difference, pp (95% CI) | p-value |
| --- | ---: | ---: |
| E3 − A0 | +17.77 [15.15, 19.68] | < 0.001 |
| E3 − CSSVD-inspired + KBS | +3.04 [1.78, 4.75] | Holm < 0.001 |
| E3 − E1 | +1.10 [0.00, 2.05] | Holm = 0.052 |

The hierarchical test opened the two Holm-adjusted comparisons only after the primary E3–A0 test succeeded. Intervals use paired resampling by source channel for CodeSwitch_OM and by sentence ID for FLEURS. They quantify evaluation-sample uncertainty. Training-seed and reference-label uncertainty remain outside these intervals.

E3 lowered CodeSwitch_OM WER by **2.61 points** (95% CI **2.20 to 2.94** lower) and CER by **2.81 points** (95% CI **2.35 to 3.21** lower). Its FLEURS test WER change was **+0.11 points** (95% CI **−0.05 to +0.28**). The low-LR Full FT arm had higher keyword recall than E3 but failed the Vietnamese retention point criterion. E1, CSSVD-inspired, and CSSVD-inspired + KBS met the retention point criterion and had intervals that extended beyond the margin.

![Paired differences in FLEURS Vietnamese test WER with 95% intervals and the +0.50 margin](figures/vietnamese-retention.svg)

Development and test have different channel populations and keyword frequency mixes. Across the six frozen checkpoints, gains relative to A0 were smaller on test. The pattern appeared for configurations outside the G4 selection procedure as well. The study cannot attribute the full dev–test difference to selection.

### Keyword frequency and errors

| Training-pool frequency | Held-out occurrences | A0 recall (%) | E3 recall (%) | Paired difference, pp (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| Frequent, ≥ 20 | 702 | 19.4 | 48.0 | +28.63 [24.25, 31.73] |
| Medium, 5–19 | 2,792 | 21.5 | 40.5 | +19.05 [16.71, 21.02] |
| Rare, 1–4 | 604 | 30.5 | 36.4 | +5.96 [2.64, 9.16] |
| Absent from the fine-tuning pool | 251 | 25.5 | 27.1 | +1.59 [−3.01, 5.56] |

The dataset-wide inventory histogram in the [README](../README.md#dataset-and-preparation) and the table above answer different questions. The histogram counts labeled types across the pinned inventory. The table groups held-out occurrences by frequency in the actual fine-tuning pool. Gipformer's pretraining vocabulary exposure is unknown.

| Strict keyword miss category | A0 | E3 |
| --- | ---: | ---: |
| Replaced by a different ASCII token | 2,605 | 2,193 |
| Omitted | 426 | 209 |
| Replaced by a Vietnamese token with diacritics | 229 | 88 |
| Inflection or suffix difference | 61 | 64 |
| Spacing difference only | 44 | 38 |
| **Total** | **3,365** | **2,592** |

There were **385** target occurrences for which at least one alternative machine reference omitted the term. Lower recall in that group can reflect harder audio, a different reference, or both. Rare and unseen targets split into many SentencePiece units were often harder. Word length and number of pieces confound that observation. This analysis compared text predictions and references, with human audio adjudication still outstanding.

## External benchmark

Gipbench results use the project evaluation's candidate scorer, verified audio materialization, and the study's decoding conditions. G3 rows are seed 0. C1 is a four-domain macro average and C0 pools the medical hard-set utterances. These summaries should be interpreted within each track and protocol.

| Configuration | C1 CS-WER ↓ | C1 WER ↓ | C1 non-English WER ↓ | C1 term recall ↑ | C0 CS-WER ↓ | C0 WER ↓ | C0 term recall ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 pretrained | 66.33 | 23.31 | 13.61 | 41.95 | 104.59 | 21.43 | 9.52 |
| Full FT | 61.25 | 27.21 | 19.60 | 40.19 | 101.38 | 25.87 | 6.08 |
| Full FT, lower LR | 57.55 | 22.91 | 15.13 | 45.92 | 99.92 | 21.78 | 8.31 |
| Partial FT | 62.42 | 24.75 | 16.24 | 41.50 | 101.84 | 23.93 | 6.99 |
| LoRA | 59.95 | 23.55 | 15.34 | 44.53 | 102.45 | 21.67 | 7.90 |
| CSSVD-inspired | 59.68 | 23.88 | 15.76 | 43.74 | 103.14 | 21.95 | 8.31 |
| Full FT + KBS | 63.34 | 27.20 | 19.17 | 40.01 | 101.53 | 25.73 | 5.47 |
| CSSVD-inspired + KBS | 59.95 | 23.76 | 15.65 | 44.05 | 101.07 | 21.67 | 8.00 |

C1 paired analyses use utterance-level resampling. Shared speakers or sources could make some intervals too narrow. C1 and C0 exhibit different transfer patterns and are not pooled. Gipbench G0 and E0 have no completed scores in the study, and benchmark coverage does not include E3 or E6.

## E6 paired experimental design

| Design item | Control | Diverse |
| --- | ---: | ---: |
| Training clips after final quarantine | 12,597 | 36,553 |
| Unique pool duration, hours before accounting for near-duplicates | 30.1533 | 87.0921 |
| Planned cumulative audio exposure, hours | 90.3777 | 90.0148 |
| Optimizer steps | 1,134 | 1,134 |
| Encoder/output learning rate | 0.0045 / 0.00045 | 0.0045 / 0.00045 |
| Weight interpolation with pretrained checkpoint | α = 0.50 | α = 0.50 |

The final design applies the same seed, virtual-epoch schedule, checkpoint step, and interpolation coefficient to both arms. The primary paired contrast is post-interpolation Diverse minus Control strict recall on types that occur **1–4 times in Pool A**. Success requires a positive point difference and a paired channel-bootstrap interval with lower bound above zero. Secondary measures include overall strict recall, WER/CER, KFP, and FLEURS Vietnamese retention. The overall recall margin is **−1.0 point** versus matched Control and the FLEURS WER margin is **+0.50 points** versus A0. E3 is a historical comparator.

The final near-duplicate screen found zero confirmation or FLEURS audio matches to either training component under the frozen detector. It flagged 187 possible overlaps within training across the two corpus components, involving 148 new-pool clips and about 0.37 hours of that pool. The screen has known sensitivity limits, and speaker and pretraining overlap are unresolved. The private training-data upload was verified. Kaggle rejected the first paired job submission before execution, so the two-arm comparison has no model scores.

## Evidence and figures

The aggregate charts use the G3 unified scoring output, the G4 selected candidate evaluation, the frozen G5 metric report, and counts obtained from the pinned corpus metadata summary. The Gipbench rows were cross-checked against the final C0/C1 scorer tables. The E6 figures are design quantities from the final freeze and amendment audit.

From the repository root, run `python3 docs/figures/render_figures.py` to regenerate the five SVG charts from the bundled aggregates.

[Figure input data](figures/aggregate_metrics.json) · [Code and data access instructions](REPRODUCIBILITY.md)
