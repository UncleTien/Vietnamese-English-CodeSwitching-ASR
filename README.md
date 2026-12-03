# English-Aware Knowledge-Preserving Fine-Tuning for Vietnamese–English Code-Switching ASR

**Research in progress · Gipformer 1.5 · Vietnamese–English automatic speech recognition**

## Research overview

Vietnamese speakers often use English technical terms, acronyms, and names inside otherwise Vietnamese sentences. An ASR system can achieve a reasonable sentence-level word error rate while still dropping or substituting the terms that carry the main meaning. Fine-tuning for these terms can also degrade the model's existing Vietnamese recognition. This study measures both outcomes on a pretrained Gipformer 1.5 transducer.

## Abstract

We compare full and partial fine-tuning, LoRA, and a CSSVD-inspired encoder adapter, then test keyword-balanced sampling, differential learning rates, and weight interpolation. The selected configuration, **E3**, combines a higher encoder learning rate with a lower output-side rate and interpolates the resulting weights halfway back toward the pretrained model. On the CodeSwitch_OM held-out test set, strict English keyword recall rose from **22.63% to 40.40%** and WER fell from **13.99% to 11.38%**. On FLEURS Vietnamese test, WER was **8.04%** versus **7.92%** for the pretrained model. The paired difference was **+0.11 percentage points** (95% CI **−0.05 to +0.28**), within the predefined **+0.50-point** non-inferiority margin. A matched-budget follow-up tests whether covering more training examples improves recall for rare terms. E6 has no verified model results in this release snapshot.

- [Problem and research questions](#problem-and-research-questions)
- [Dataset and preparation](#dataset-and-preparation)
- [Gipformer 1.5 architecture](#gipformer-15-architecture)
- [Methodology and experimental setup](#methodology-and-experimental-setup)
- [Evaluation and results](#evaluation-and-results)
- [Research status and roadmap](#research-status-and-roadmap)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [References](#references)

## Problem and research questions

The objective is to improve labeled English keyword recall in Vietnamese speech while controlling changes in Vietnamese WER and false keyword insertions. The complete study follows three questions.

1. How much can fine-tuning improve English keyword recognition under an explicit Vietnamese retention criterion?
2. How do different trainable parameter scopes, keyword sampling, and weight interpolation affect that trade-off?
3. At matched optimizer steps and similar cumulative audio exposure, does broader training coverage help terms that are rare in the control pool?

### Related work

Zipformer provides the multi-rate encoder and ScaledAdam optimizer used in the Icefall recipe. LoRA provides a low-rank parameter-efficient comparison. Vander Eeckt and Van hamme motivate both pretrained-weight interpolation and the singular-value-tail adaptation studied here. CanVEC and ViMedCSS provide context for natural conversation and medical code-switching. FLEURS provides read Vietnamese speech for a separate retention measure. The [references](#references) link to these sources.

## Dataset and preparation

The pinned CodeSwitch_OM snapshot contains **49,729 utterances spanning 118.575 hours**, derived from 7,873 videos across 3,072 channels. Its English annotations contain **51,997 keyword occurrences across 2,386 types**. The 30 most frequent types account for only **3.04%** of labeled occurrences. Machine-generated references and partially annotated English spans constrain the conclusions to the labeled targets. The dataset card declares no dataset license. This repository contains processing code, synthetic fixtures, and aggregate evidence. Audio, transcripts, row-level metadata, protected references, and checkpoints remain in their authorized stores.

```mermaid
flowchart LR
  A["Pinned CodeSwitch_OM metadata"] --> B["Normalize text and validate tokenizer"]
  B --> C["Check strict keyword anchors and text eligibility"]
  C --> D["Split channel-connected groups 80 / 10 / 10"]
  D --> E["Materialize authorized audio by split"]
  E --> F["Audio QA, duplicate checks and reconciliation"]
  F --> G["Train and development pools"]
  F --> H["Held-out test audio"]
```

Channel-connected groups keep shared channels and videos together. Speaker IDs are unavailable. Text eligibility and keyword-sampling eligibility are assessed separately. Audio checks add integrity, clipping, and duplicate controls before final eligibility. The initial fine-tuning pool contained 12,597 audio-verified clips (30.15 hours).

![Number of labeled keyword types in each dataset-wide frequency bin](docs/figures/keyword-frequency.svg)

## Gipformer 1.5 architecture

The checkpoint used here has **68.63 million RNN-T parameters**, including a six-stack Zipformer2 encoder. It takes 80-bin log-Mel filterbanks from 16 kHz audio. The stateless prediction network sees the two preceding output labels. A 512-dimensional joiner combines the acoustic and label representations and predicts over 2,000 SentencePiece unigram units. The RNN-T architecture and tokenizer stay fixed across comparisons.

```mermaid
flowchart LR
  A["16 kHz waveform"] --> B["80-bin log-Mel filterbanks"]
  B --> C["Six-stack Zipformer2 encoder"]
  C --> D["512-dimensional joiner"]
  E["Two previous output labels"] --> F["Stateless prediction network"]
  F --> D
  D --> G["RNN-T greedy decoding"]
  G --> H["SentencePiece transcript"]
```

## Methodology and experimental setup

| Method | What was tested and why |
| --- | --- |
| Full fine-tuning | Updates the 68.63M RNN-T parameters. Measures unconstrained adaptation and the retention cost of different learning rates. |
| Partial fine-tuning | Updates the prediction network, joiner, and two projection layers (4.63M parameters). Tests whether changes on the output side can improve recognition with the rest of the model frozen. |
| LoRA | Rank-8 updates on 288 encoder linear matrices (2.07M trainable parameters). Provides a parameter-matched baseline for encoder adaptation. |
| CSSVD-inspired fine-tuning | Approximate rotations in the low-energy singular subspace of the same 288 encoder matrices (2.23M parameters, tail setting 0.40). This single-task adaptation implements tail rotation. The continual-learning averaging step from the original paper lies outside its scope. |
| Keyword-balanced sampling | Reweights train examples containing rare labeled targets while controlling repeated exposure. Tested with Full FT and CSSVD-inspired fine-tuning. |
| Differential learning rate | Gives the encoder side and output side separate rates to test where adaptation helps and where it degrades Vietnamese recognition. |
| Weight interpolation | Moves from the pretrained model toward the adapted model in weight space. Tests whether part of the English gain can be retained with smaller Vietnamese regression. |
| Data diversity | E6 compares the original Pool A with a larger eligible training pool while matching optimizer steps and closely matching cumulative exposure. |

```mermaid
flowchart LR
  A["A0 pretrained baseline"] --> B["G3 adaptation and sampling comparisons"]
  B --> C["G4 differential learning rates"]
  C --> D["Weight interpolation and dev selection"]
  D --> E["G5 held-out confirmation of E3"]
  E --> F["G6 paired data diversity follow-up"]
```

The main comparisons use the same published model checkpoint and tokenizer, pinned Icefall recipe, pruned RNN-T loss, ScaledAdam with Eden, and greedy decoding. G3 Stage B uses four epochs and 1,512 optimizer steps. Selected LoRA and CSSVD-inspired variants were repeated over three seeds. The four-epoch comparison is a fixed-budget comparison. G4 uses development data to choose the interpolation source and coefficient. G5 evaluates the frozen model on held-out audio.

**E3** uses the third-epoch E2b checkpoint, trained with encoder-side LR **0.0045** and output-side LR **0.00045**. The interpolation is **θ(E3) = θ(pretrained) + 0.50 × [θ(E2b) − θ(pretrained)]**. Raw E2b reached **56.31%** strict recall on development data and **8.29%** FLEURS dev WER. Interpolation yielded **41.86%** strict recall and **6.98%** FLEURS dev WER, meeting the development-stage retention criterion.

## Evaluation and results

| Evaluation setting | Purpose |
| --- | --- |
| CodeSwitch_OM validation and FLEURS Vietnamese dev | Method screening, development comparison, and E3 selection. |
| CodeSwitch_OM held-out test and FLEURS Vietnamese test | Frozen-model confirmation. The main internal analysis includes 4,577 utterances and 4,349 eligible keyword occurrences. FLEURS test includes 857 clips. |
| Gipbench C1 and C0 | External evaluation of G3 seed-0 configurations with benchmark-defined English spans. C1 is reported as a mean across domains and C0 as pooled medical hard-set results. |
| G6 confirmation pool and FLEURS Vietnamese train split | Separate evaluation-only data for the planned E6 comparison. The FLEURS split name refers to the upstream dataset. |

**WER** and **CER** are edit rates on words and characters. **Strict keyword recall** measures recovery of exact labeled occurrences present in the normalized reference. **Keyword false-positive proxy (KFP)** counts excess occurrences from a frozen training vocabulary per reference token. **Vietnamese retention** is measured as the change in FLEURS Vietnamese WER from A0. Gipbench uses its own span-based CS-WER and term recall definitions.

### Held-out test results

| Configuration | Strict keyword recall ↑ | CodeSwitch_OM WER ↓ | CodeSwitch_OM CER ↓ | FLEURS Vietnamese WER ↓ |
| --- | ---: | ---: | ---: | ---: |
| A0 pretrained | 22.63% | 13.99% | 10.34% | 7.92% |
| **E3 differential LR + interpolation** | **40.40%** | **11.38%** | **7.53%** | **8.04%** |
| E1 weight interpolation | 39.30% | 11.52% | 7.60% | 8.34% |
| CSSVD-inspired + KBS | 37.36% | 11.81% | 7.91% | 8.22% |
| CSSVD-inspired | 37.57% | 11.99% | 8.01% | 8.23% |
| Full FT, lower LR | 42.15% | 11.28% | 7.59% | 8.70% |

![Strict English keyword recall on held-out CodeSwitch_OM](docs/figures/keyword-recall.svg)

Lower-LR Full FT had the highest recall in the six-model held-out comparison. Its Vietnamese WER increase of **+0.77 points** exceeded the **+0.50-point** retention margin. E3 was the only adapted configuration that met all held-out decision criteria and demonstrated Vietnamese non-inferiority.

### Statistical analysis and error analysis

The primary E3 comparison used paired cluster resampling by channel on CodeSwitch_OM and by sentence ID on FLEURS. E3 improved held-out strict keyword recall over A0 by **17.77 points** (95% CI **15.15 to 19.68**). The E3 advantage over CSSVD-inspired + KBS was **3.04 points** (Holm-adjusted **p < 0.001**). The advantage over E1 was **1.10 points** (**p = 0.052**), so the comparison was inconclusive. The result for terms absent from the fine-tuning pool was also inconclusive (**+1.59 points**, 95% CI **−3.01 to +5.56**).

On the held-out set, E3 reduced word deletions from **5,656 to 3,497**. Substitution with another ASCII token remained the largest keyword miss category, accounting for **2,193 of 2,592** misses. Reference disagreements and tokenizer fragmentation were examined as diagnostic clues. The experiment did not isolate their causal effects.

### Research findings

- In the development comparison, CSSVD-inspired fine-tuning improved strict recall over parameter-matched LoRA by **6.34 to 8.25 points** across three seeds and met the Vietnamese retention point criterion. KBS did not demonstrate a consistent incremental recall gain.
- In Gipbench C1, the lower-LR Full FT configuration achieved **57.55% CS-WER** versus **66.33%** for A0. Non-English-span WER increased for all adapted configurations in C1. On the C0 medical hard set, every adapted configuration had lower term recall than A0. E3 was evaluated on the internal and FLEURS test sets. Gipbench coverage is limited to G3 configurations.
- Gains on held-out CodeSwitch_OM were largest for terms that were frequent or moderately frequent in the training pool. The study has yet to establish gains for unseen terms or generalization across accents or domains.

[Development, held-out and external results, interval plots, and error breakdown](docs/EVALUATION.md)

## Research status and roadmap

**Research in Progress as of 3 December 2026.** G2 baseline, G3 fine-tuning comparisons, G4 selection, and G5 held-out confirmation have measured results. G6/E6 has frozen its design and evaluation code, completed dataset and CPU readiness checks, and verified private training-data staging. Kaggle rejected the first job submission before execution. E6 training has yet to run and there are no model scores. The new confirmation set uses 1,258 audio-verified clips, including 321 rare-keyword occurrences across 102 channels.

```mermaid
flowchart LR
  A["E6-Control: 12,597 clips / 30.15 h"] --> C["1,134 steps per arm"]
  B["E6-Diverse: 36,553 clips / 87.09 h"] --> C
  C --> D["Same seed and LR schedule, about 90 exposure hours"]
  D --> E["Fixed interpolation alpha = 0.50"]
  E --> F["Paired rare-keyword recall on confirmation set"]
  E --> G["Vietnamese retention on FLEURS evaluation-only set"]
```

```mermaid
flowchart LR
  A["G2 baseline: complete"] --> B["G3 method comparison: complete"]
  B --> C["G4 candidate selection: complete"]
  C --> D["G5 held-out confirmation: complete"]
  D --> E["G6 paired expansion: in progress"]
  E --> F["Repeat seeds and external validation: future"]
```

### Limitations and future research

CodeSwitch_OM references are machine-generated and keyword labels are incomplete. Formal human audio QA has yet to be performed. The internal test shares data and labeling provenance with the training corpus, and FLEURS is read speech. Pretraining overlap and speaker overlap are unresolved. E3 confirmation uses one training seed. External scores cover only selected benchmark tracks, and the current study does not demonstrate accent robustness.

The planned next analyses are the matched E6 comparison, repeat-seed stability for differential training and interpolation, and evaluation with human-verified references in additional domains. A human-annotated benchmark would also support more reliable accent and multiword-span analysis.

## Reproducibility

See [Reproducibility](docs/REPRODUCIBILITY.md) for the CPU checks, upstream dependencies, and steps for researchers with authorized inputs. The primary code paths are `audio_pipeline/` for preparation and model stages, `research/` for evaluation and experiment utilities, and `notebooks/` for the corresponding Kaggle workflows. The evaluation tables and figures are available in [Evaluation](docs/EVALUATION.md), with an [aggregate figure dataset](docs/figures/aggregate_metrics.json).

## References

- Graves, *Sequence Transduction with Recurrent Neural Networks*. [arXiv](https://arxiv.org/abs/1211.3711)
- Yao et al., *Zipformer: A Faster and Better Encoder for Automatic Speech Recognition*. [arXiv](https://arxiv.org/abs/2310.11230)
- G-Group AI Lab, *Gipformer 1.5 68M RNN-T*. [Model card](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt)
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv](https://arxiv.org/abs/2106.09685)
- Vander Eeckt and Van hamme, *Parameter-Efficient Continual Learning for Automatic Speech Recognition*. [arXiv](https://arxiv.org/abs/2606.09342)
- Vander Eeckt and Van hamme, *Weight Averaging: A Simple Yet Effective Method to Overcome Catastrophic Forgetting in Automatic Speech Recognition*. [IEEE DOI](https://doi.org/10.1109/ICASSP49357.2023.10095147)
- Nguyen and Bryant, *CanVEC: The Canberra Vietnamese–English Code-Switching Natural Speech Corpus*. [ACL Anthology](https://aclanthology.org/2020.lrec-1.507/)
- Nguyen et al., *ViMedCSS: A Vietnamese Medical Code-Switching Speech Dataset & Benchmark*. [ACL Anthology](https://aclanthology.org/2026.lrec-1.445/)
- Conneau et al., *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*. [arXiv](https://arxiv.org/abs/2205.12446)
- nhatminh, *CodeSwitch_OM*. [Dataset card](https://huggingface.co/datasets/nhatminh/code_switch_OM)
