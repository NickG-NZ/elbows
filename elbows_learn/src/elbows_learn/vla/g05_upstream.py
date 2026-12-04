"""Launch the unchanged upstream policy with a negotiated lossless wire envelope.

This file runs inside the isolated upstream environment; it doesn't load hardware.
"""

import importlib.util

from g05_transport import ENCODING, decompress_request


def main() -> None:
    spec = importlib.util.spec_from_file_location("g05_upstream_server", "/opt/GalaxeaVLA/scripts/serve_policy.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    original_pack = upstream.packb
    original_unpack = upstream.unpackb

    def pack(value):
        if isinstance(value, dict) and "action_steps" in value:
            value = {**value, "request_encoding": ENCODING}
        return original_pack(value)

    def unpack(payload):
        return original_unpack(decompress_request(payload))

    upstream.packb = pack
    upstream.unpackb = unpack
    upstream.main()


if __name__ == "__main__":
    main()
