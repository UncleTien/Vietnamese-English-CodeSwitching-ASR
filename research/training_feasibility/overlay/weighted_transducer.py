# Copyright    2021-2023  Xiaomi Corp.        (authors: Fangjun Kuang,
#                                                       Wei Kang,
#                                                       Zengwei Yao)
#
# See LICENSE.Apache-2.0 for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CP3.3 isolated overlay for icefall commit f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1 (upstream NOT modified).

`forward_transducer_per_utt` reproduces the logic of upstream `AsrModel.forward_transducer`
(egs/librispeech/ASR/zipformer/model.py, Apache-2.0, (c) the icefall authors) with ONE change: both k2 losses are
called with reduction="none", so they return a vector of shape (B,) instead of the sum. Pruning-range computation
(rnnt_loss_smoothed(return_grad=True) -> get_rnnt_prune_ranges -> do_rnnt_pruning) is unchanged. This file is
therefore a derivative of Apache-2.0 code and is distributed under Apache-2.0 (see overlay/NOTICE.md).

N1a = per-UTTERANCE weights on these losses (not token/span-level POI weighting).
"""
import k2
import torch
from icefall.utils import add_sos, torch_autocast


def forward_transducer_per_utt(model, encoder_out, encoder_out_lens, y, y_lens, prune_range=5, am_scale=0.0,
                               lm_scale=0.0):
    """Returns (simple_loss[B], pruned_loss[B]); sum(...) equals the upstream (sum-reduced) values."""
    blank_id = model.decoder.blank_id
    sos_y = add_sos(y, sos_id=blank_id)
    sos_y_padded = sos_y.pad(mode="constant", padding_value=blank_id)
    decoder_out = model.decoder(sos_y_padded)
    y_padded = y.pad(mode="constant", padding_value=0).to(torch.int64)
    boundary = torch.zeros((encoder_out.size(0), 4), dtype=torch.int64, device=encoder_out.device)
    boundary[:, 2] = y_lens
    boundary[:, 3] = encoder_out_lens
    lm = model.simple_lm_proj(decoder_out)
    am = model.simple_am_proj(encoder_out)
    with torch_autocast(enabled=False):
        simple_loss, (px_grad, py_grad) = k2.rnnt_loss_smoothed(
            lm=lm.float(), am=am.float(), symbols=y_padded, termination_symbol=blank_id,
            lm_only_scale=lm_scale, am_only_scale=am_scale, boundary=boundary,
            reduction="none",                      # <-- the only functional change
            return_grad=True)
    ranges = k2.get_rnnt_prune_ranges(px_grad=px_grad, py_grad=py_grad, boundary=boundary, s_range=prune_range)
    am_pruned, lm_pruned = k2.do_rnnt_pruning(am=model.joiner.encoder_proj(encoder_out),
                                              lm=model.joiner.decoder_proj(decoder_out), ranges=ranges)
    logits = model.joiner(am_pruned, lm_pruned, project_input=False)
    with torch_autocast(enabled=False):
        pruned_loss = k2.rnnt_loss_pruned(
            logits=logits.float(), symbols=y_padded, ranges=ranges, termination_symbol=blank_id,
            boundary=boundary,
            reduction="none")                      # <-- the only functional change
    return simple_loss, pruned_loss


def weighted_loss(model, x, x_lens, y, w_hat, prune_range=5, am_scale=0.0, lm_scale=0.25, simple_scale=0.5):
    """sum_i w_hat_i * (simple_scale*simple_i + pruned_i); w_hat must already be normalised (cp33_core)."""
    enc, enc_lens = model.forward_encoder(x, x_lens)
    rs = y.shape.row_splits(1)
    y_lens = rs[1:] - rs[:-1]
    s, p = forward_transducer_per_utt(model, enc, enc_lens, y, y_lens, prune_range, am_scale, lm_scale)
    per_utt = simple_scale * s + p
    w = w_hat.to(per_utt.device, per_utt.dtype)
    return (per_utt * w).sum(), per_utt
