"""Build the Gipformer 1.5 AsrModel through the *unmodified* upstream icefall `train.get_model`.

Run only inside the pinned training venv (needs torch, k2, lhotse, kaldifeat, icefall deps).
No upstream file is edited; this only adds sys.path entries.
"""
import argparse
import sys

# Gipformer 1.5 configuration as strings (icefall `_to_int_tuple` calls .split on them).
# Source: notebook testftgipformer.ipynb (strict load OK) == icefall add_model_arguments defaults
# (verified in notebook C55 output). Any difference vs the parser default is returned in `diffs`.
EXPECTED_CFG = {
    "num_encoder_layers": "2,2,3,4,3,2",
    "downsampling_factor": "1,2,4,8,4,2",
    "feedforward_dim": "512,768,1024,1536,1024,768",
    "num_heads": "4,4,4,8,4,4",
    "encoder_dim": "192,256,384,512,384,256",
    "encoder_unmasked_dim": "192,192,256,256,256,192",
    "cnn_module_kernel": "31,31,15,15,15,31",
    "query_head_dim": "32",
    "value_head_dim": "12",
    "pos_head_dim": "4",
}


def add_paths(icefall_dir):
    for p in (icefall_dir, icefall_dir + "/egs/librispeech/ASR/zipformer"):
        if p not in sys.path:
            sys.path.insert(0, p)


def build_model(icefall_dir, use_ctc):
    add_paths(icefall_dir)
    from train import add_model_arguments, get_model, get_params  # upstream, unmodified

    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    args = parser.parse_args([])
    params = get_params()
    params.update(vars(args))
    diffs = {k: [str(params.get(k)), v] for k, v in EXPECTED_CFG.items() if str(params.get(k)) != v}
    params.update(EXPECTED_CFG)
    params.vocab_size = 2000
    params.blank_id = 0
    params.context_size = 2
    params.decoder_dim = 512
    params.joiner_dim = 512
    params.use_transducer = True
    params.use_ctc = bool(use_ctc)
    params.use_attention_decoder = False
    params.use_cr_ctc = False
    model = get_model(params)
    return model, params, diffs
