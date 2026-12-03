"""Read the pinned repository file hash before Hugging Face redirects to CDN."""
import re

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
SIZE = 2073226755


def source_pin_from_head(status, headers):
    h = {k.lower(): v for k, v in headers.items()}
    if status != 302 or h.get("x-repo-commit") != REVISION:
        raise ValueError("FLEURS repository redirect/revision changed")
    try:
        size = int(h["x-linked-size"])
    except (KeyError, ValueError) as exc:
        raise ValueError("FLEURS repository linked size absent") from exc
    digest = h.get("x-linked-etag", "").strip('"')
    if size != SIZE or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("FLEURS repository linked size/hash invalid")
    return size, digest
