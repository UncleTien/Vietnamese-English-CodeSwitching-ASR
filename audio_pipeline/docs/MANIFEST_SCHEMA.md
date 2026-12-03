# Master manifest schema `manifest-v1`

Generated from `src/prep_v2/schema.py`. Audio fields are NULL/PENDING until materialisation and validation.

| Group | Field | Type | Nullable | Description |
|---|---|---|---|---|
| identity | `sample_id` | string | no | Stable id = official dataset `id` (verified unique) or deterministic derived id; never a row index |
| identity | `original_sample_id` | string | yes | Official `id` from the source dataset (`<youtube_id>_<start_ms>_<end_ms>`) |
| identity | `id_source` | string | no | official_id | official_id_duplicated | derived_from_source_fields | unresolvable |
| identity | `dataset_repo` | string | no | Source dataset repository id |
| identity | `dataset_revision` | string | no | FULL pinned revision hash (40 hex) |
| identity | `source_split` | string | no | Split name in the source dataset (`train`) |
| identity | `youtube_id` | string | yes | Source video id |
| identity | `channel_id` | string | yes | Derived stable id = sha1(NFC casefold channel name)[:12]; video-level (rows with empty channel inherit it) |
| identity | `channel_name` | string | yes | Channel name as in source (video-level modal name when the row's own value is empty) |
| identity | `source_shard` | string | yes | Parquet shard file; NULL until shard mapping is VERIFIED |
| identity | `source_row_locator` | string | yes | `<split>#<global row index in pinned revision>` as served by the Dataset Server (index, not an identifier) |
| identity | `shard_mapping_status` | string | no | UNVERIFIED | VERIFIED |
| identity | `yt_start` | float | yes | Segment start in video (s) |
| identity | `yt_end` | float | yes | Segment end in video (s) |
| identity | `youtube_url` | string | yes | Source URL with ?t= |
| identity | `metadata_checksum` | string | no | sha256 of canonical JSON of the source metadata record (no audio) |
| identity | `processing_version` | string | no | Pipeline version |
| audio | `duration_sec` | float | yes | Duration from source metadata (s) |
| audio | `audio_path` | string | yes | NULL until materialised |
| audio | `audio_checksum` | string | yes | SHA-256 of the WAV file; NULL until materialised |
| audio | `sample_rate` | int | yes | NULL until measured |
| audio | `channels` | int | yes | NULL until measured |
| audio | `audio_validation_status` | string | no | PENDING | VALID | WARNING | FAILED |
| audio | `materialization_status` | string | no | PENDING | MATERIALIZED | FAILED | SKIPPED |
| transcript | `raw_text` | string | yes | Source `text` (golden label), unchanged |
| transcript | `normalized_text` | string | yes | Tokenizer-ready text (NFC, UPPER, no punctuation, controlled number verbalisation) |
| transcript | `candidate_normalized_text` | string | yes | Normalised text with number CANDIDATES applied where available (only for NEEDS_REVIEW numbers) |
| transcript | `normalization_status` | string | no | NORMALIZED | NEEDS_REVIEW | EMPTY |
| transcript | `normalization_rules_applied` | list[string] | no | Rule ids that changed the text |
| transcript | `normalization_version` | string | no | Normaliser version |
| transcript | `contains_number` | bool | no | Any digit-containing token |
| transcript | `number_type` | list[string] | no | Detected number categories |
| transcript | `number_normalization_status` | string | no | NO_NUMBER | ALL_CONVERTED | PARTIAL_NEEDS_REVIEW | NEEDS_REVIEW |
| transcript | `normalization_confidence_category` | string | no | NOT_APPLICABLE | HIGH | MEDIUM | REVIEW_REQUIRED (categorical, not a score) |
| transcript | `normalization_notes` | list[string] | no | Notes/reason codes for number handling |
| transcript | `unk_count_before` | int | no | <unk> pieces for the notebook baseline normalisation of raw_text |
| transcript | `unk_count_after` | int | no | <unk> pieces for normalized_text |
| transcript | `text_youtube` | string | yes | Source `text_youtube` (YouTube caption) |
| transcript | `text_v5` | string | yes | Source `text_v5` |
| transcript | `text_gemini` | string | yes | Source `text_gemini` |
| english | `target_words` | list[string] | no | Source anchor keywords, unchanged |
| english | `normalized_target_words` | list[string] | no | target_words under the same normalisation |
| english | `detected_english_words` | list[string] | no | Heuristic likely-English tokens (+ located targets); NOT human verified |
| english | `detected_english_spans` | list[object] | no | [{start,end,text,token_start,token_end,n_tokens,sources,kind,proper_name_possible}] offsets in normalized_text |
| english | `target_word_matches` | list[object] | no | Per-target match status/location |
| english | `keyword_match_status` | string | no | EXACT_MATCH | NORMALIZED_MATCH | PARTIAL_MATCH | NO_MATCH | MISSING_LABEL | AMBIGUOUS |
| english | `keyword_annotation_method` | string | no | Method id |
| english | `keyword_annotation_version` | string | no | Method version |
| english | `keyword_annotation_confidence_category` | string | no | Categorical evidence level (not a score) |
| english | `heuristic_english_tokens_not_in_targets` | int | no | Likely-English tokens that are not target words (unlabelled English) |
| quality | `label_source` | string | yes | Source provenance of `text` (informational; never an exclusion criterion) |
| quality | `quality_flags` | list[string] | no | Record-level flags |
| quality | `overlap_class` | string | no | NONE | OVERLAP_MINOR | OVERLAP_MAJOR | EXACT_SEGMENT_DUPLICATE (temporal overlap is not necessarily duplicate audio) |
| quality | `redundancy_group_id` | string | yes | Group of temporally overlapping segments within a video |
| quality | `transcript_dup_group_id` | string | yes | Group of rows sharing identical normalised transcript |
| quality | `text_asr_eligibility` | string | no | Text/metadata level: ELIGIBLE | NEEDS_REVIEW | INELIGIBLE |
| quality | `text_keyword_eligibility` | string | no | Text/metadata level for keyword-based sampling |
| quality | `asr_training_eligibility` | string | no | ELIGIBLE | NEEDS_REVIEW | INELIGIBLE | PENDING_AUDIO_VALIDATION (final needs audio validation) |
| quality | `keyword_sampling_eligibility` | string | no | Same domain, for keyword-based sampling only |
| quality | `exclusion_reason` | list[string] | no | Reason codes for ASR non-eligibility |
| quality | `keyword_exclusion_reasons` | list[string] | no | Reason codes for keyword-sampling non-eligibility |
| quality | `review_status` | string | no | NOT_REQUIRED | PENDING_REVIEW | NOT_APPLICABLE_INELIGIBLE (no per-record human verification exists) |
| split | `split` | string | no | train | validation | internal_test |
| split | `group_id` | string | no | Connected group (channels + videos + duplicate transcripts) - never split across partitions |
| split | `split_version` | string | no | Split algorithm/config version |
