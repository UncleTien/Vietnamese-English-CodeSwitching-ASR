import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
REPO = os.path.dirname(os.path.dirname(HERE))
TOK_DIR = os.path.join(REPO, "research/dataset_v2/outputs/tokenizer_artifacts")
SNAP = os.path.join(REPO, "research/dataset_v2/outputs/cache/code_switch_OM_metadata_snapshot.jsonl.gz")
