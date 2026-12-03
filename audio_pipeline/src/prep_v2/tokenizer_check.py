"""SentencePiece (UNIGRAM, 2000 pieces) validation helpers. Never modifies the tokenizer. Artifacts checked by SHA-256 + ids."""
import os
from .util import sha256_file

class TokenizerCheck:
    def __init__(self, tok_dir, expected=None, expected_sha=None):
        import sentencepiece as spm
        self.dir = tok_dir
        self.bpe_path = os.path.join(tok_dir, "bpe.model"); self.tokens_path = os.path.join(tok_dir, "tokens.txt")
        self.sp = spm.SentencePieceProcessor(model_file=self.bpe_path)
        self.unk = self.sp.unk_id()
        self._cache = {}
        self.expected = expected or {}
        self.expected_sha = expected_sha or {}

    def verify_artifacts(self):
        """Returns dict of checks (all must be True for a valid pin)."""
        out = {"bpe_model_sha256": sha256_file(self.bpe_path), "tokens_txt_sha256": sha256_file(self.tokens_path)}
        if self.expected_sha:
            out["bpe_model_sha256_matches"] = out["bpe_model_sha256"] == self.expected_sha.get("bpe")
            out["tokens_txt_sha256_matches"] = out["tokens_txt_sha256"] == self.expected_sha.get("tokens")
        lines = [l.rstrip("\n").rsplit(" ", 1) for l in open(self.tokens_path, encoding="utf-8")]
        out["vocab_size"] = self.sp.get_piece_size()
        out["tokens_txt_matches_model"] = len(lines) == out["vocab_size"] and all(
            self.sp.id_to_piece(i) == p and int(n) == i for i, (p, n) in enumerate(lines))
        out["blank_id_piece"] = self.sp.id_to_piece(0); out["sos_eos_piece"] = self.sp.id_to_piece(1); out["unk_id"] = self.unk
        e = self.expected
        if e:
            out["ids_match_expected"] = (out["vocab_size"] == e.get("vocab_size") and self.unk == e.get("unk_id")
                                         and self.sp.id_to_piece(0) == "<blk>" and self.sp.id_to_piece(1) == "<sos/eos>")
        return out

    def encode_word(self, w):
        r = self._cache.get(w)
        if r is None:
            ids = self.sp.encode(w, out_type=int)
            r = self._cache[w] = (len(ids), sum(1 for i in ids if i == self.unk))
        return r

    def unk_stats(self, text):
        """(n_pieces, n_unk, n_words, n_words_with_unk) for a text (SentencePiece splits per whitespace word)."""
        np_ = nu = nw = nwu = 0
        for w in text.split():
            p, u = self.encode_word(w)
            np_ += p; nu += u; nw += 1; nwu += (u > 0)
        return np_, nu, nw, nwu

    def unk_count(self, text):
        return self.unk_stats(text)[1]

    def fragmentation(self, word):
        """pieces per character for an (already normalised, UPPER) word."""
        if not word:
            return None
        n, u = self.encode_word(word) if " " not in word else (sum(self.encode_word(x)[0] for x in word.split()), 0)
        return n / max(len(word.replace(" ", "")), 1)
