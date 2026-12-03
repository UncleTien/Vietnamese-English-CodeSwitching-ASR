"""Transport regression fixtures; no network or protected audio."""
import unittest
import http.client

from prep_v2 import hf_meta as H
from exact_range import MeteredExactRangeSource


class Reply:
    def __init__(self, body, start, end, total=100, **headers):
        self.status = 206
        self.headers = {"Content-Range": f"bytes {start}-{end}/{total}", **headers}
        self.body = body
        self.closed = False

    def read(self, n):
        return self.body[:n]

    def close(self):
        self.closed = True


class TransportTests(unittest.TestCase):
    def source(self, opener, **kw):
        return MeteredExactRangeSource("https://example.invalid/revision/object", opener=opener,
                                       sleeper=lambda _: None, piece_bytes=4, **kw)

    def test_truncated_body_retried_with_fresh_response(self):
        replies = []
        def opener(url, headers):
            r = Reply(b"a" if not replies else b"abcd", 0, 3)
            replies.append(r)
            return r
        s = self.source(opener)
        self.assertEqual(s.read_range(0, 4), b"abcd")
        self.assertEqual(s.stats["retries"], 1)
        self.assertEqual(s.stats["failed_body_bytes"], 1)
        self.assertTrue(all(r.closed for r in replies))

    def test_protocol_mismatch_never_retried(self):
        calls = []
        def opener(url, headers):
            calls.append(1)
            return Reply(b"abcd", 1, 4)
        s = self.source(opener)
        self.assertRaises(H.RangeNotHonored, s.read_range, 0, 4)
        self.assertEqual(len(calls), 1)

    def test_full_file_response_rejected_without_read(self):
        class FullReply(Reply):
            def read(self, n):
                raise AssertionError("must not read unrestricted body")
        calls = []
        def opener(url, headers):
            reply = FullReply(b"secret full object", 0, 3)
            reply.status = 200
            calls.append(reply)
            return reply
        s = self.source(opener)
        self.assertRaises(H.RangeNotHonored, s.read_range, 0, 4)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].closed)

    def test_content_length_and_encoding_rejected(self):
        for header in ({"Content-Length": "3"}, {"Content-Encoding": "gzip"}):
            with self.subTest(header=header):
                s = self.source(lambda u, h: Reply(b"abcd", 0, 3, **header))
                self.assertRaises(H.RangeNotHonored, s.read_range, 0, 4)

    def test_interruption_then_retry_exhaustion(self):
        class Broken(Reply):
            def read(self, n):
                raise ConnectionResetError("synthetic reset")
        calls = []
        def opener(u, h):
            calls.append(1)
            return Broken(b"", 0, 3)
        s = self.source(opener)
        self.assertRaises(H.TransientRangeError, s.read_range, 0, 4)
        self.assertEqual(len(calls), 3)

    def test_incomplete_read_partial_bytes_metered(self):
        class Broken(Reply):
            def read(self, n):
                raise http.client.IncompleteRead(b"ab", 2)
        s = self.source(lambda u, h: Broken(b"", 0, 3), attempts=2)
        self.assertRaises(H.TransientRangeError, s.read_range, 0, 4)
        self.assertEqual(s.stats["failed_body_bytes"], 4)

    def test_revision_size_drift_fails_closed(self):
        def opener(u, h):
            a, b = map(int, h["Range"].split("=")[1].split("-"))
            return Reply(b"abcd", a, b, total=100 if a == 0 else 101)
        s = self.source(opener)
        self.assertRaises(H.RangeNotHonored, s.read_range, 0, 8)
        self.assertEqual(s.ranges, [])

    def test_piece_boundaries_and_request_cap(self):
        seen = []
        def opener(u, h):
            a, b = map(int, h["Range"].split("=")[1].split("-"))
            seen.append((a, b))
            return Reply(bytes(range(a, b+1)), a, b)
        s = self.source(opener, max_requests=2)
        self.assertEqual(s.read_range(0, 8), bytes(range(8)))
        self.assertEqual(seen, [(0, 3), (4, 7)])
        with self.assertRaises(BaseException):
            s.read_range(8, 9)

    def test_default_audio_range_uses_two_four_mib_requests(self):
        seen = []
        def opener(url, headers):
            start, end = map(int, headers["Range"].split("=")[1].split("-"))
            seen.append((start, end))
            return Reply(b"x" * (end-start+1), start, end, total=16*2**20)
        source = MeteredExactRangeSource("https://example.invalid/pinned", opener=opener,
                                         max_bytes=8*2**20, max_requests=2)
        self.assertEqual(len(source.read_range(0, 8*2**20)), 8*2**20)
        self.assertEqual(seen, [(0, 4*2**20-1), (4*2**20, 8*2**20-1)])


if __name__ == "__main__":
    unittest.main()
