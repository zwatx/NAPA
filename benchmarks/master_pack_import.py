"""Normalize the trusted local November pickle without retaining its embedded image buffers."""

from __future__ import annotations

import pickle
import struct

PIXELS_OMITTED = object()


def _read_payload(fmt, wrapper=bytes):
    def load(unpickler):
        size = struct.unpack(fmt, unpickler.read(struct.calcsize(fmt)))[0]
        if size <= 65536:
            unpickler.append(wrapper(unpickler.read(size)))
            return
        # Keep the original memo structure and consume buffers in bounded chunks.
        remaining = size
        while remaining:
            block = unpickler.read(min(remaining, 1024 * 1024))
            if not block:
                raise EOFError("truncated embedded pickle buffer")
            remaining -= len(block)
        unpickler.append(PIXELS_OMITTED)

    return load


class MetadataUnpickler(pickle._Unpickler):
    dispatch = {
        **pickle._Unpickler.dispatch,
        pickle.BINBYTES[0]: _read_payload("<I"),
        pickle.BINBYTES8[0]: _read_payload("<Q"),
        pickle.BYTEARRAY8[0]: _read_payload("<Q", bytearray),
    }

    def find_class(self, module, name):
        constructor = super().find_class(module, name)
        if name not in {"_frombuffer", "frombuffer", "_reconstruct"}:
            return constructor

        def without_pixels(*args):
            return None if any(value is PIXELS_OMITTED for value in args) else constructor(*args)

        return without_pixels
