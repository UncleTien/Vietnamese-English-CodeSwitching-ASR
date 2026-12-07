# Results (aggregate; rendered from `results/*.json`)
## Negative control, Vietnamese read speech (300 clips)
| System | WER % | ΔWER pp [95% CI] | False-listed | Added /1,000 words [95% CI] |
|---|---|---|---|---|
| Context Graph + glossary | 6.20 | +0.16 [+0.04, +0.28] | 1 | 0.11 [0.00, 0.34] |
| Context Graph + distractor list | 6.24 | +0.20 [+0.04, +0.37] | 4 | 0.33 [0.00, 0.89] |
| CTC spotter + glossary | 6.10 | +0.00 [+0.00, +0.00] | 7 | 0.78 [0.22, 1.46] |
| CTC spotter + distractor list | 6.13 | +0.03 [+0.00, +0.09] | 9 | 1.00 [0.33, 1.87] |
"Within registered margins" is not "harmless": the Context Graph made WER measurably worse (interval excludes 0); the spotter's false-insertion rate met the 1.0/1,000 reference only as a point estimate (upper interval end above 1.0).
## Exploratory evaluation, ViMedCSS validation
A0 greedy: WER 18.67% (CER 16.21%), keyword recall 1/111; A0 beam 4: WER 18.56% (CER 16.12%), recall 1/111.

| System | Keyword recall (Δ) | TP / false-listed | ΔWER pp [95% CI] | False-listed events (per 1,000 words) |
|---|---|---|---|---|
| Context Graph + glossary | 14.4% (+13.5 pp [+7.5, +20.6]) | 16 / 22 | +0.29 [+0.17, +0.43] | 22 (0.49 [0.29, 0.71]) |
| Context Graph + distractor list | n/a (0 reference occurrences) | 0 / 8 | +0.32 [+0.21, +0.43] | 8 (0.18 [0.07, 0.31]) |
| Context Graph, completion-only reward | 2.7% (+1.8 pp [+0.0, +4.9]) | 3 / 6 | +0.01 [-0.00, +0.02] | 6 (0.13 [0.04, 0.25]) |
| CTC spotter (paper rule) + glossary | 27.9% (+27.0 pp [+18.3, +36.1]) | 31 / 59 | -0.07 [-0.11, -0.03] | 59 (1.32 [0.96, 1.71]) |
| CTC spotter + distractor list | n/a (0 reference occurrences) | 0 / 40 | +0.01 [+0.00, +0.02] | 40 (0.89 [0.61, 1.22]) |
| CTC spotter, per-token rule | 23.4% (+22.5 pp [+13.9, +31.5]) | 26 / 33 | -0.06 [-0.09, -0.03] | 33 (0.74 [0.48, 1.02]) |
| CTC spotter, mean-floor rule | 22.5% (+21.6 pp [+13.5, +30.4]) | 25 / 37 | -0.06 [-0.09, -0.02] | 37 (0.83 [0.57, 1.11]) |
Every row uses the matched baseline (graph systems vs beam-4, spotter systems vs greedy). Exploratory: no confirmatory level is claimed (111 occurrences, 74 videos).
## Statistical power (synthetic): P(recall non-inferiority at −3 pp) when the true loss is 5% of the baseline's true positives, by number of positive occurrences: 111: 0.29 / 250: 0.44 / 500: 0.70 / 800: 0.90.
