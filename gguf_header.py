"""Reads a GGUF's architecture from its header, without loading the model."""

import os
import struct

# GGUF metadata value types: id -> size in bytes (fixed-size ones only).
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_STRING, _ARRAY = 8, 9
_MAX_TEXT = 1 << 16  # longest key / architecture believed

_cache = {}  # path -> ((mtime_ns, size), architecture)


def read_architecture(path):
    """``general.architecture`` (e.g. "gemma4"), or None if the file isn't a
    readable GGUF or doesn't say. Cached until the file changes."""
    try:
        stat = os.stat(path)
        stamp = (stat.st_mtime_ns, stat.st_size)
        cached = _cache.get(path)
        if cached and cached[0] == stamp:
            return cached[1]
        with open(path, "rb") as f:
            arch = _scan(f, stat.st_size)
    except (OSError, ValueError, struct.error):
        return None  # not cached: the file may still be downloading
    _cache[path] = (stamp, arch)
    return arch


def _scan(f, size):
    def unpack(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

    def skip(n):
        if f.tell() + n > size:
            raise ValueError("truncated GGUF")
        f.seek(n, 1)

    def text():
        n = unpack("Q")
        if n > _MAX_TEXT:
            raise ValueError("implausible GGUF string length")
        return f.read(n).decode("utf-8", "replace")

    def skip_value(kind):
        if kind in _SIZES:
            skip(_SIZES[kind])
        elif kind == _STRING:
            skip(unpack("Q"))
        elif kind == _ARRAY:
            item, count = unpack("I"), unpack("Q")
            if item in _SIZES:
                skip(_SIZES[item] * count)
            else:
                for _ in range(count):
                    skip_value(item)
        else:
            raise ValueError(f"unknown GGUF value type {kind}")

    if f.read(4) != b"GGUF" or unpack("I") < 2:
        raise ValueError("not a GGUF v2+ file")
    unpack("Q")  # tensor count
    for _ in range(unpack("Q")):
        key, kind = text(), unpack("I")
        if key == "general.architecture" and kind == _STRING:
            return text()
        skip_value(kind)
    return None
