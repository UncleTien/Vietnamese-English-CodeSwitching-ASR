# Contextual keyword biasing for Vietnamese–English code-switching ASR (exploratory research)

> **Status: exploratory research, completed.** Personal, non-commercial learning project. Nothing here establishes a new state-of-the-art method; several hypotheses were *not* confirmed. The original source code is released under the MIT licence (see `LICENSE`); third-party material keeps its own terms (see `NOTICE.md`).

## 1. Project Overview
This repository documents an independent study of **inference-time contextual biasing** for a pretrained Vietnamese ASR model (Gipformer 1.5, a 68M-parameter Zipformer RNN-T with a CTC head) on Vietnamese speech with embedded English terms. Two mechanisms were evaluated without changing model weights: a **Context Graph** inside transducer beam search and a **CTC-based word spotter**. The study then analysed why they err, and implemented and *synthetically* verified a confidence-aware rejection extension (not empirically validated).
Contents: documentation, aggregate results, figures, a minimal NumPy-only implementation of the spotter and the extension, and synthetic unit tests. **Not included:** audio, transcripts, predictions, model weights, word lists, dataset identifiers.

## 2. Research Motivation
Vietnamese ASR systems often fail on English technical terms inserted in Vietnamese sentences (medical talks, technology, education). Retraining requires data and risks forgetting; a supplied keyword list that biases decoding is cheap but can insert wrong words. Quantifying *recovery versus damage* — and understanding the mechanisms — was the aim.

## 3. Research Questions
1. Can a supplied keyword list improve recognition of English terms in Vietnamese speech with the model unchanged?
2. What do the two mechanisms cost (WER, false detections) and why?
3. Can a confidence- or prior-based acceptance rule reduce false detections at comparable recall? (implemented; **not** shown empirically)

## 4. Methodology
* **Model:** Gipformer 1.5 68M RNN-T with its CTC head (pretrained, unchanged; CPU inference, 4 threads); decoding code from icefall (Apache-2.0). Model source and hashes are in `docs/REPRODUCIBILITY.md`.
* **Keyword lists:** a 500-word list of English medical terms (single words, 5–18 letters, a fixed frequency band) derived by a deterministic rule from the NCI Thesaurus, and a matched distractor list built to balance frequency, length and token count. Frozen before any evaluation data were seen. **The lists are not included in this candidate** (licence review pending).
* **Systems:** matched A0 greedy / beam-4 baselines; Context Graph with a boundary-aware adapter (score 3.0); completion-only variant (diagnostic); CTC word spotter (own re-implementation of the idea in Andrusenko et al., arXiv:2406.07096 — not an exact reproduction) with three scoring rules.
* **Parameter selection** (graph score, spotter bonus): on a separate Vietnamese read-speech set (FLEURS vi), never on the evaluation data.
* **Data:** (a) FLEURS vi (CC BY 4.0), 300 evaluation clips as a *negative control* (no English words expected); (b) ViMedCSS validation (Nguyen et al., LREC 2026; CC BY 4.0 tag; source audio YouTube-derived, rights unresolved): 1,714 utterances, 4 silent clips excluded, evaluated 1,710 utterances / 44,837 reference words / 1,019 source videos. Only **111** reference occurrences of the 38 glossary terms exist in it — far too few for confirmatory claims.
* **Metrics:** keyword recall/precision/F1 (strict alignment-based), WER, CER, excess false-listed words per 1,000 reference words (words of the list in the output that are not in the reference), 95% paired source-video cluster bootstrap (10,000 resamples). Results were independently recomputed with separate code (85 checks, all agree).

## 5. System Architecture
```mermaid
flowchart LR
  A[Audio] --> E[Zipformer encoder]
  E --> T[RNN-T greedy / beam search]
  E --> C[CTC head: log-probabilities]
  K[Keyword list] --> G[Context Graph]
  G -. partial/complete match rewards .-> T
  C --> W[CTC word spotter: trie search over frames]
  K --> W
  W --> R[Candidate hits]
  R --> X{Acceptance: original rule / P5 prior / P1 confidence}
  T --> M[Transcript fusion: replace overlapped words]
  X --> M
  M --> O[Output text]
```
Confidence-aware extension (stages kept separate): acoustic evidence → keyword score → confidence estimate → acceptance decision (can only *remove* hits) → fusion.

## 6. Experimental Results
Negative control (Vietnamese read speech, 300 clips, ~9,000 words, no English terms expected; paired bootstrap over clips):

| System | WER % | ΔWER vs matched baseline (pp) | False-listed words | Added per 1,000 words |
|---|---|---|---|---|
| Context Graph + glossary | 6.20 | +0.16 [+0.04, +0.28] | 1 | 0.11 [0.00, 0.34] |
| Context Graph + distractor list | 6.24 | +0.20 [+0.04, +0.37] | 4 | 0.33 [0.00, 0.89] |
| CTC spotter + glossary | 6.10 | +0.00 [+0.00, +0.00] | 7 | 0.78 [0.22, 1.46] |
| CTC spotter + distractor list | 6.13 | +0.03 [+0.00, +0.09] | 9 | 1.00 [0.33, 1.87] |

Exploratory evaluation, ViMedCSS validation (supplied-keyword recall; **111 reference occurrences, 38 terms, 74 videos**). A0 greedy: WER 18.67% (CER 16.21%), keyword recall 1/111; A0 beam 4: WER 18.56% (CER 16.12%), recall 1/111.

| System | Keyword recall (Δ vs matched baseline) | TP / false-listed | ΔWER pp [95% CI] | False-listed events (per 1,000 words) |
|---|---|---|---|---|
| Context Graph + glossary | 14.4% (+13.5 pp [+7.5, +20.6]) | 16 / 22 | +0.29 [+0.17, +0.43] | 22 (0.49 [0.29, 0.71]) |
| Context Graph + distractor list | n/a (0 reference occurrences) | 0 / 8 | +0.32 [+0.21, +0.43] | 8 (0.18 [0.07, 0.31]) |
| Context Graph, completion-only reward | 2.7% (+1.8 pp [+0.0, +4.9]) | 3 / 6 | +0.01 [-0.00, +0.02] | 6 (0.13 [0.04, 0.25]) |
| CTC spotter (paper rule) + glossary | 27.9% (+27.0 pp [+18.3, +36.1]) | 31 / 59 | -0.07 [-0.11, -0.03] | 59 (1.32 [0.96, 1.71]) |
| CTC spotter + distractor list | n/a (0 reference occurrences) | 0 / 40 | +0.01 [+0.00, +0.02] | 40 (0.89 [0.61, 1.22]) |
| CTC spotter, per-token rule | 23.4% (+22.5 pp [+13.9, +31.5]) | 26 / 33 | -0.06 [-0.09, -0.03] | 33 (0.74 [0.48, 1.02]) |
| CTC spotter, mean-floor rule | 22.5% (+21.6 pp [+13.5, +30.4]) | 25 / 37 | -0.06 [-0.09, -0.02] | 37 (0.83 [0.57, 1.11]) |

Compute (CPU, 4 threads, 3.4 h of audio): real-time factor ≈ 0.038 greedy, ≈ 0.070 beam-4 (graph beam ≈ plain beam), CTC spotter adds ≈ 0.0010; peak memory ≈ 1.32 GiB.

![keyword recall](figures/fig1_keyword_recall.png)
![WER and CER change](figures/fig3_wer_cer_difference.png)
![false-listed rate](figures/fig4_false_listed.png)
![recall vs WER](figures/fig5_recall_vs_wer.png)
The dashed line in the false-listed figure is the 1.0-per-1,000-words safety reference level used in the study protocol; it is shown for orientation and was not applied as a pass/fail test in this exploratory run. Other figures: `fig2` (precision/F1 counts), `fig6` (runtime), `fig7` (recovered vs false-listed counts).

## 7. Key Research Findings
Evidence classes: **Observed** = measured here; **Mechanism-supported** = observation plus an intervention or an analytic derivation; **Synthetic**; **Hypothesis**; **Inconclusive**.
| # | Finding | Class |
|---|---|---|
| 1 | The CTC spotter raised supplied-keyword recall from 0.9% to 27.9% on ViMedCSS validation with ΔWER -0.07 pp, but produced 59 false-listed words (precision 34%) | Observed (exploratory, 111 occurrences) |
| 2 | The Context Graph raised recall (+13.5 pp) but **worsened WER** (+0.29 pp) and changed 645 of 1,710 utterances, mostly without any listed word involved; the distractor list cost the same | Observed |
| 3 | Removing the graph's *partial-match* reward (completion-only) removed the disturbance (ΔWER +0.01) but also most of the recovery (recall +1.8 pp) | Mechanism-supported (intervention, one setting: beam 4, score 3.0) |
| 4 | Spotter false detections were mostly substitutions of words the baseline already had wrong (50 of 59) and mostly on list words that never occur in the audio (45 of 59); a distractor list produced comparable spurious detections | Observed |
| 5 | The "paper" spotter rule accepts a candidate whose per-frame probability is ≈ 8% of a rival's at bonus 3.0 (closed form, confirmed numerically); the threshold does not depend on word length | Synthetic/analytic |
| 6 | The three scoring rules trade recall against false detections along one frontier; none dominated (intervals overlap) | Observed / Inconclusive |
| 7 | Spotter score and token count separate true from false detections only moderately (AUROC ≈ 0.7–0.76, in-sample, n = 30 true / 59 false hits) | Observed, hypothesis-generating |
| 8 | Confidence-aware acceptance reduces false detections at comparable recall | **Hypothesis — not tested on real data** |
| 9 | Whether Context Graph rewards help with wider beams or other scores | Unresolved |

## 8. Confidence-aware Keyword Acceptance
Two *rejectors* were implemented and verified synthetically; **neither was evaluated on real audio and neither is claimed to be better.**
* **P5 — glossary-size/multiplicity prior:** accept a candidate only if `margin ≥ η·log(N_eff/n_ref)`; `N_eff` is the list size, the number of similar-length entries, or that number collapsed over shared prefixes. η = 0 reproduces the original output.
* **P1 — calibrated confidence acceptance:** features computed from the CTC log-probabilities only (margin to the rival path, acoustic log-likelihood ratio, posteriors, blank mass, competitor margin…). Reference-derived features are refused in code; scores are called probabilities only after a held-out reliability report; fitting on the completed exploratory evaluation data is refused.
* **Diagnostics** for every candidate (accepted and rejected) are defined in `docs/METHODOLOGY.md`.

## 9. Synthetic Verification
`src/tests` (10 tests, NumPy only): instrumented output equals the original spotter on 40 random matrices × 3 rules; diagnostics do not change outputs; forced alignment equals brute force; rejectors can only remove hits; label-leaking features and forbidden calibration data are refused; reliability reporting and infeasible budgets behave as specified.
Synthetic multiplicity study (arbitrary noise model; *relative* behaviour only): false accepts per null utterance of the original spotter grow with list size and are much larger for short entries; the P5 penalty removed them in this model.

| List size | Entry length (tokens) | False accepts / null utterance, original | with P5 (η = 1) |
|---|---|---|---|
| 10 | 4 | 0.000 | 0.000 |
| 50 | 4 | 0.025 | 0.000 |
| 250 | 4 | 0.150 | 0.000 |
| 1000 | 4 | 0.417 | 0.000 |
| 250 | 2 | 7.958 | 0.000 |
| 250 | 3 | 1.342 | 0.000 |
| 250 | 6 | 0.000 | 0.000 |
| 250 | 8 | 0.000 | 0.000 |

Prospective power analysis (synthetic): joint non-inferiority (−3 pp recall) and ≥30% false-detection-reduction success has power ≈ 111: 0.29 / 250: 0.44 / 500: 0.70 / 800: 0.90 (positives needed; true loss 1.4 pp) — i.e. ≈ 800 independent positive occurrences are needed for ≈ 85–90% power.

## 10. Limitations
See `docs/LIMITATIONS.md`. In short: one dataset, 111 keyword occurrences of 38 terms (concentrated), videos assumed independent; references partly machine-generated; only supplied keywords evaluated (no open-vocabulary claim); Vietnamese-only WER unavailable; false-listed bounds for clustered data are approximations; pretraining overlap of the model with the evaluation data is unknown; **source-audio rights of the YouTube-derived recordings are unresolved** (data used locally and privately, never redistributed); no independent unobserved evaluation set with adequate support could be found, so confidence-aware acceptance remains unvalidated.

## 11. Reproducibility
`docs/REPRODUCIBILITY.md`: what can be re-run (synthetic tests and study, in minutes, NumPy only) and what cannot be re-run from this repository (real-data results need the model, the dataset, icefall and the private word lists; versions, hashes and the protocol are documented).

## 12. Future Work
`docs/FUTURE_WORK.md` lists directions as open possibilities only; none is planned or scheduled.

## 13. References and Attribution
`docs/REFERENCES.md`, `docs/THIRD_PARTY_LICENSES.md`. Datasets: ViMedCSS (Nguyen et al., LREC 2026, arXiv:2602.12911); FLEURS (Conneau et al., arXiv:2205.12446). Keyword-list source: NCI Thesaurus (CC BY 4.0, modified). Model: Gipformer 1.5 68M RNN-T (Hugging Face, licence tag MIT). Method inspiration: Andrusenko et al., arXiv:2406.07096.
