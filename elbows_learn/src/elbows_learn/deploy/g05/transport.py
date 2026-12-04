"""Lossless request envelope for Modal's 2 MiB WebSocket message limit."""

import zlib

ENCODING = "zlib-v1"
PREFIX = b"ELBOWS-ZLIB-1\x00"
MAX_MESSAGE_BYTES = 2 * 1024 * 1024
MAX_OBSERVATION_BYTES = 8 * 1024 * 1024


def compress_request(payload: bytes) -> bytes:
    if len(payload) > MAX_OBSERVATION_BYTES:
        raise ValueError("G0.5 observation exceeds the 8 MiB decoded limit")
    encoded = PREFIX + zlib.compress(payload, level=1)
    if len(encoded) > MAX_MESSAGE_BYTES:
        raise ValueError("Compressed G0.5 observation exceeds Modal's 2 MiB limit; reduce camera resolution")
    return encoded


def decompress_request(payload: bytes) -> bytes:
    if not payload.startswith(PREFIX):
        return payload  # Retain upstream clients' uncompressed protocol.
    decoder = zlib.decompressobj()
    result = decoder.decompress(payload[len(PREFIX) :], MAX_OBSERVATION_BYTES + 1)
    if len(result) > MAX_OBSERVATION_BYTES or decoder.unconsumed_tail:
        raise ValueError("G0.5 observation exceeds the 8 MiB decoded limit")
    if not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid compressed G0.5 observation")
    return result
