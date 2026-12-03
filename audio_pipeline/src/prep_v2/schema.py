"""Master manifest schema (manifest-v1). Single source of truth for validation and generated documentation."""
from . import MANIFEST_SCHEMA_VERSION

# (name, type, nullable, group, description)
FIELDS = [
    # identity / provenance
    ("sample_id", "string", False, "identity", "Stable id = official dataset `id` (verified unique) or deterministic derived id; never a row index"),
    ("original_sample_id", "string", True, "identity", "Official `id` from the source dataset (`<youtube_id>_<start_ms>_<end_ms>`)"),
    ("id_source", "string", False, "identity", "official_id | official_id_duplicated | derived_from_source_fields | unresolvable"),
    ("dataset_repo", "string", False, "identity", "Source dataset repository id"),
    ("dataset_revision", "string", False, "identity", "FULL pinned revision hash (40 hex)"),
    ("source_split", "string", False, "identity", "Split name in the source dataset (`train`)"),
    ("youtube_id", "string", True, "identity", "Source video id"),
    ("channel_id", "string", True, "identity", "Derived stable id = sha1(NFC casefold channel name)[:12]; video-level (rows with empty channel inherit it)"),
    ("channel_name", "string", True, "identity", "Channel name as in source (video-level modal name when the row's own value is empty)"),
    ("source_shard", "string", True, "identity", "Parquet shard file; NULL until shard mapping is VERIFIED"),
    ("source_row_locator", "string", True, "identity", "`<split>#<global row index in pinned revision>` as served by the Dataset Server (index, not an identifier)"),
    ("shard_mapping_status", "string", False, "identity", "UNVERIFIED | VERIFIED"),
    ("yt_start", "float", True, "identity", "Segment start in video (s)"),
    ("yt_end", "float", True, "identity", "Segment end in video (s)"),
    ("youtube_url", "string", True, "identity", "Source URL with ?t="),
    ("metadata_checksum", "string", False, "identity", "sha256 of canonical JSON of the source metadata record (no audio)"),
    ("processing_version", "string", False, "identity", "Pipeline version"),
    # audio
    ("duration_sec", "float", True, "audio", "Duration from source metadata (s)"),
    ("audio_path", "string", True, "audio", "NULL until materialised"),
    ("audio_checksum", "string", True, "audio", "SHA-256 of the WAV file; NULL until materialised"),
    ("sample_rate", "int", True, "audio", "NULL until measured"),
    ("channels", "int", True, "audio", "NULL until measured"),
    ("audio_validation_status", "string", False, "audio", "PENDING | VALID | WARNING | FAILED"),
    ("materialization_status", "string", False, "audio", "PENDING | MATERIALIZED | FAILED | SKIPPED"),
    # transcript
    ("raw_text", "string", True, "transcript", "Source `text` (golden label), unchanged"),
    ("normalized_text", "string", True, "transcript", "Tokenizer-ready text (NFC, UPPER, no punctuation, controlled number verbalisation)"),
    ("candidate_normalized_text", "string", True, "transcript", "Normalised text with number CANDIDATES applied where available (only for NEEDS_REVIEW numbers)"),
    ("normalization_status", "string", False, "transcript", "NORMALIZED | NEEDS_REVIEW | EMPTY"),
    ("normalization_rules_applied", "list[string]", False, "transcript", "Rule ids that changed the text"),
    ("normalization_version", "string", False, "transcript", "Normaliser version"),
    ("contains_number", "bool", False, "transcript", "Any digit-containing token"),
    ("number_type", "list[string]", False, "transcript", "Detected number categories"),
    ("number_normalization_status", "string", False, "transcript", "NO_NUMBER | ALL_CONVERTED | PARTIAL_NEEDS_REVIEW | NEEDS_REVIEW"),
    ("normalization_confidence_category", "string", False, "transcript", "NOT_APPLICABLE | HIGH | MEDIUM | REVIEW_REQUIRED (categorical, not a score)"),
    ("normalization_notes", "list[string]", False, "transcript", "Notes/reason codes for number handling"),
    ("unk_count_before", "int", False, "transcript", "<unk> pieces for the notebook baseline normalisation of raw_text"),
    ("unk_count_after", "int", False, "transcript", "<unk> pieces for normalized_text"),
    ("text_youtube", "string", True, "transcript", "Source `text_youtube` (YouTube caption)"),
    ("text_v5", "string", True, "transcript", "Source `text_v5`"),
    ("text_gemini", "string", True, "transcript", "Source `text_gemini`"),
    # english annotation
    ("target_words", "list[string]", False, "english", "Source anchor keywords, unchanged"),
    ("normalized_target_words", "list[string]", False, "english", "target_words under the same normalisation"),
    ("detected_english_words", "list[string]", False, "english", "Heuristic likely-English tokens (+ located targets); NOT human verified"),
    ("detected_english_spans", "list[object]", False, "english", "[{start,end,text,token_start,token_end,n_tokens,sources,kind,proper_name_possible}] offsets in normalized_text"),
    ("target_word_matches", "list[object]", False, "english", "Per-target match status/location"),
    ("keyword_match_status", "string", False, "english", "EXACT_MATCH | NORMALIZED_MATCH | PARTIAL_MATCH | NO_MATCH | MISSING_LABEL | AMBIGUOUS"),
    ("keyword_annotation_method", "string", False, "english", "Method id"),
    ("keyword_annotation_version", "string", False, "english", "Method version"),
    ("keyword_annotation_confidence_category", "string", False, "english", "Categorical evidence level (not a score)"),
    ("heuristic_english_tokens_not_in_targets", "int", False, "english", "Likely-English tokens that are not target words (unlabelled English)"),
    # quality
    ("label_source", "string", True, "quality", "Source provenance of `text` (informational; never an exclusion criterion)"),
    ("quality_flags", "list[string]", False, "quality", "Record-level flags"),
    ("overlap_class", "string", False, "quality", "NONE | OVERLAP_MINOR | OVERLAP_MAJOR | EXACT_SEGMENT_DUPLICATE (temporal overlap is not necessarily duplicate audio)"),
    ("redundancy_group_id", "string", True, "quality", "Group of temporally overlapping segments within a video"),
    ("transcript_dup_group_id", "string", True, "quality", "Group of rows sharing identical normalised transcript"),
    ("text_asr_eligibility", "string", False, "quality", "Text/metadata level: ELIGIBLE | NEEDS_REVIEW | INELIGIBLE"),
    ("text_keyword_eligibility", "string", False, "quality", "Text/metadata level for keyword-based sampling"),
    ("asr_training_eligibility", "string", False, "quality", "ELIGIBLE | NEEDS_REVIEW | INELIGIBLE | PENDING_AUDIO_VALIDATION (final needs audio validation)"),
    ("keyword_sampling_eligibility", "string", False, "quality", "Same domain, for keyword-based sampling only"),
    ("exclusion_reason", "list[string]", False, "quality", "Reason codes for ASR non-eligibility"),
    ("keyword_exclusion_reasons", "list[string]", False, "quality", "Reason codes for keyword-sampling non-eligibility"),
    ("review_status", "string", False, "quality", "NOT_REQUIRED | PENDING_REVIEW | NOT_APPLICABLE_INELIGIBLE (no per-record human verification exists)"),
    # split
    ("split", "string", False, "split", "train | validation | internal_test"),
    ("group_id", "string", False, "split", "Connected group (channels + videos + duplicate transcripts) - never split across partitions"),
    ("split_version", "string", False, "split", "Split algorithm/config version"),
]
NAMES = [f[0] for f in FIELDS]
_TYPES = {"string": str, "float": (int, float), "int": int, "bool": bool}

def validate_record(r):
    """Return list of problems (empty = valid)."""
    errs = []
    for name, typ, nullable, _, _ in FIELDS:
        if name not in r:
            errs.append(f"missing:{name}"); continue
        v = r[name]
        if v is None:
            if not nullable: errs.append(f"null_not_allowed:{name}")
            continue
        if typ.startswith("list["):
            if not isinstance(v, list): errs.append(f"type:{name}")
        elif typ == "object":
            if not isinstance(v, dict): errs.append(f"type:{name}")
        elif typ == "int":
            if isinstance(v, bool) or not isinstance(v, int): errs.append(f"type:{name}")
        elif not isinstance(v, _TYPES[typ]) or (typ != "bool" and isinstance(v, bool) and typ != "bool"):
            errs.append(f"type:{name}")
    extra = set(r) - set(NAMES)
    if extra: errs.append("extra:" + ",".join(sorted(extra)))
    return errs

def json_schema():
    props = {}
    for name, typ, nullable, grp, desc in FIELDS:
        t = {"string": "string", "float": "number", "int": "integer", "bool": "boolean", "object": "object"}.get(typ, "array")
        props[name] = {"type": [t, "null"] if nullable else t, "description": desc}
        if typ.startswith("list["):
            props[name]["items"] = {"type": "object" if "object" in typ else "string"}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "CodeSwitch_OM prep-v2 master manifest", "version": MANIFEST_SCHEMA_VERSION,
            "type": "object", "required": NAMES, "properties": props, "additionalProperties": False}

def schema_markdown():
    lines = [f"# Master manifest schema `{MANIFEST_SCHEMA_VERSION}`", "", "Generated from `src/prep_v2/schema.py`. Audio fields are NULL/PENDING until materialisation and validation.", "",
             "| Group | Field | Type | Nullable | Description |", "|---|---|---|---|---|"]
    for name, typ, nullable, grp, desc in FIELDS:
        lines.append(f"| {grp} | `{name}` | {typ} | {'yes' if nullable else 'no'} | {desc} |")
    return "\n".join(lines) + "\n"
