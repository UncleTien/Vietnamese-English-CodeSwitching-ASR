"""Bounded exact HTTP Range transport; no unrestricted fetch or disk cache."""
import http.client
import random
import re
import time

import requests
import urllib3

from prep_v2 import hf_meta as H


class RangeBudgetStop(BaseException):
    pass


class ShortRangeBody(OSError):
    pass


class ExactOpener:
    def __init__(self, inner=None, timeout=120):
        self.session = requests.Session() if inner is None else None
        self.inner = inner or self._open
        self.timeout = timeout
        self.requests = []

    def _open(self, url, headers):
        response = self.session.get(url, headers=headers, stream=True,
                                    timeout=(20, self.timeout))
        class StreamResponse:
            status = response.status_code
            headers = response.headers
            def read(self, n):
                return response.raw.read(n, decode_content=False)
            def close(self):
                response.close()
        return StreamResponse()

    def reset_connection(self):
        if self.session is not None:
            self.session.close()
            self.session = requests.Session()

    def __call__(self, url, headers):
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", headers.get("Range", ""))
        if not match:
            raise H.RangeNotHonored("missing exact Range")
        start, end = map(int, match.groups())
        response = self.inner(url, headers)
        try:
            if response.status != 206:
                raise H.RangeNotHonored(f"Range response status {response.status}, expected 206")
            parsed = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not parsed or (int(parsed[1]), int(parsed[2])) != (start, end):
                raise H.RangeNotHonored("Content-Range mismatch")
            total = int(parsed[3])
            if total <= end:
                raise H.RangeNotHonored("Content-Range total invalid")
            encoding = response.headers.get("Content-Encoding", "identity").lower()
            if encoding != "identity":
                raise H.RangeNotHonored("encoded Range body rejected")
            length = response.headers.get("Content-Length")
            if length is not None and int(length) != end - start + 1:
                raise H.RangeNotHonored("Content-Length mismatch")
        except Exception:
            response.close()
            raise
        self.requests.append((start, end + 1, total))
        return response


class MeteredExactRangeSource:
    def __init__(self, url, *, opener=None, max_bytes=64*2**20, max_requests=128,
                 piece_bytes=4*2**20, attempts=3, sleeper=time.sleep):
        self.url = url
        self.opener = ExactOpener(opener)
        self.max_bytes, self.max_requests = max_bytes, max_requests
        self.piece_bytes, self.attempts, self.sleep = piece_bytes, attempts, sleeper
        self._size = None
        self.ranges = []
        self.stats = {"requests": 0, "http_bytes_received": 0, "retries": 0, "failed_body_bytes": 0}

    def size(self):
        if self._size is None:
            self.read_range(0, 1)
        return self._size

    def _piece(self, start, end):
        want = end - start
        for attempt in range(self.attempts):
            if self.stats["requests"] >= self.max_requests:
                raise RangeBudgetStop("Range request cap exceeded")
            if self.stats["http_bytes_received"] + want > self.max_bytes:
                raise RangeBudgetStop("Range byte cap exceeded")
            self.stats["requests"] += 1
            response = None
            try:
                response = self.opener(self.url, {"Range": f"bytes={start}-{end-1}",
                                                  "Accept-Encoding": "identity"})
                total = self.opener.requests[-1][2]
                if self._size is not None and self._size != total:
                    raise H.RangeNotHonored("remote object size changed")
                self._size = total
                data = response.read(want + 1)
                self.stats["http_bytes_received"] += len(data)
                if len(data) != want:
                    self.stats["failed_body_bytes"] += len(data)
                    raise ShortRangeBody(f"range {start}-{end-1} returned {len(data)} bytes, expected {want}")
                return data
            except H.RangeNotHonored:
                raise
            except (OSError, TimeoutError, http.client.IncompleteRead,
                    requests.exceptions.RequestException, urllib3.exceptions.HTTPError) as exc:
                if isinstance(exc, http.client.IncompleteRead):
                    partial_bytes = len(exc.partial)
                    self.stats["http_bytes_received"] += partial_bytes
                    self.stats["failed_body_bytes"] += partial_bytes
                self.opener.reset_connection()
                if attempt + 1 == self.attempts:
                    raise H.TransientRangeError(f"range {start}-{end-1} failed after {self.attempts} attempts: {exc}") from exc
                self.stats["retries"] += 1
                self.sleep(min(4.0, 0.5 * 2**attempt) + random.uniform(0, 0.25))
            finally:
                if response is not None:
                    response.close()

    def read_range(self, start, end):
        if not (0 <= start < end):
            raise H.ForbiddenRange("invalid range")
        pieces = [self._piece(a, min(end, a+self.piece_bytes)) for a in range(start, end, self.piece_bytes)]
        data = b"".join(pieces)
        if len(data) != end-start:
            raise H.RangeNotHonored("assembled Range length mismatch")
        self.ranges.append((start, end))
        return data
