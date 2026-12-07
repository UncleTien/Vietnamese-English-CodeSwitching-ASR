# Limitations
1. **Support:** 111 occurrences of 38 terms from 74 videos (top-5 terms ≈ 40%); the registered confirmatory targets (800 occurrences, 300 clusters) were not met, so results are exploratory.
2. **Independence:** videos are assumed independent; speaker/channel dependence is unknown and would widen intervals. False-listed upper bounds under clustering are approximations (design effect 2.0 is a planning assumption, not an estimate).
3. **References:** the dataset's transcripts are partly machine-generated (reported inter-annotator κ = 0.65 on a sample); WER/CER include reference noise. Acoustic alignment of text to speech was not verified.
4. **Scope:** only supplied keywords were scored; no claim about open-vocabulary recognition. A Vietnamese-only WER is not available (no reliable word-level language tagging).
5. **Model exposure:** whether the pretrained model saw the evaluation recordings is unknown.
6. **Synthetic components:** the multiplicity study uses an arbitrary noise model (relative behaviour only); the confidence-aware rejectors are verified synthetically, not on real audio, and no calibrator was fitted.
7. **Parameters:** graph score, spotter bonus and rules were chosen on a different, read-speech set; they may not be optimal for conversational speech; only beam 4 was studied.
8. **Rights:** source-audio rights of the YouTube-derived recordings are unresolved; data were used locally and are not redistributed.
9. **Literature:** only one cited method paper (arXiv:2406.07096) was read in full; other references are cited from abstracts. No novelty claim is made.
