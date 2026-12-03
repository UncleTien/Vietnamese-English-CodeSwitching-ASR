"""Regression checks for the repository SHA versus redirected CDN ETag."""
import unittest

from fleurs_source_pin import source_pin_from_head


class SourcePinTests(unittest.TestCase):
    def setUp(self):
        self.headers = {
            "X-Repo-Commit": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
            "X-Linked-Size": "2073226755",
            "X-Linked-ETag": '"6a754f3497f7b9b60549963372a7780bf2e60d2508030aec917da57a86af9251"',
            "ETag": '"0b31e514f460e7c285c265562f62e47d7c847c964e74e21188d7237b1146c0ff"',
        }

    def test_uses_repository_linked_sha_not_cdn_etag(self):
        self.assertEqual(source_pin_from_head(302, self.headers),
                         (2073226755, "6a754f3497f7b9b60549963372a7780bf2e60d2508030aec917da57a86af9251"))

    def test_rejects_changed_revision(self):
        headers = dict(self.headers, **{"X-Repo-Commit": "0" * 40})
        with self.assertRaises(ValueError):
            source_pin_from_head(302, headers)

    def test_rejects_missing_linked_sha_even_if_cdn_etag_present(self):
        headers = {k: v for k, v in self.headers.items() if k != "X-Linked-ETag"}
        with self.assertRaises(ValueError):
            source_pin_from_head(302, headers)

    def test_rejects_wrong_size_or_status(self):
        with self.assertRaises(ValueError):
            source_pin_from_head(200, self.headers)
        with self.assertRaises(ValueError):
            source_pin_from_head(302, dict(self.headers, **{"X-Linked-Size": "12"}))


if __name__ == "__main__":
    unittest.main()
