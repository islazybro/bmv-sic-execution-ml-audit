"""Deterministic canonical JSON serialization, SHA-256 hashing, and exclusive writes."""
from hashlib import sha256
import json
import os


def canonical(value):
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
            allow_nan=False,
        )
        + "\n"
    ).encode()


def digest(value):
    return sha256(value).hexdigest()


def write_exclusive(path, content):
    with path.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
