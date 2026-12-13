"""Collect host launch timestamps independently of device pricing and verification."""

import ctypes
from pathlib import Path


class Stamp(ctypes.Structure):
    _fields_ = [("ns", ctypes.c_uint64), ("kind", ctypes.c_uint64)]


class SubmissionProbe:
    def __init__(self, library):
        self.lib = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        self.lib.simrl_begin.restype = ctypes.c_uint64
        self.lib.simrl_rows.argtypes = [ctypes.POINTER(ctypes.POINTER(Stamp))]
        self.lib.simrl_rows.restype = ctypes.c_size_t
        code = self.lib.simrl_subscribe()
        if code:
            raise RuntimeError(f"CUPTI submission subscription failed with code {code}.")

    def begin(self):
        self.origin = self.lib.simrl_begin()

    def end(self):
        self.lib.simrl_end()

    def read(self):
        rows = ctypes.POINTER(Stamp)()
        count = self.lib.simrl_rows(ctypes.byref(rows))
        return [[rows[i].kind, (rows[i].ns - self.origin) / 1000] for i in range(count)]

    def close(self):
        if self.lib.simrl_unsubscribe():
            raise RuntimeError("CUPTI submission unsubscription failed.")
