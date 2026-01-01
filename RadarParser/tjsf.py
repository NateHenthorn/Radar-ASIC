from __future__ import annotations
import re
import struct
from pathlib import Path
from typing import Any
import numpy as np

def parse_tjsfdata_text(tjsf_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    txt = tjsf_path.read_bytes().decode("utf-8", errors="replace")

    for line in txt.splitlines():
        line = line.strip()
        if not line.startswith("#"):
            continue
        m = re.match(r"#\s*([A-Za-z0-9_]+)\s*=\s*(.+)\s*$", line)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        try:
            if "." in v or "e" in v.lower():
                out[k] = float(v)
            else:
                out[k] = int(v)
        except Exception:
            out[k] = v
    return out

def _read_u32_be(b: bytes, off: int) -> int:
    return struct.unpack_from(">I", b, off)[0]

def load_tjsfadvanceddata(adv_path: Path) -> np.ndarray:
    b = adv_path.read_bytes()
    if len(b) < 8:
        raise RuntimeError("advanceddata too small")

    bins_a = _read_u32_be(b, 0)
    bins_c = _read_u32_be(b, 4)

    payload = b[8:]
    if len(payload) % 4 != 0:
        raise RuntimeError("advanceddata not float32-aligned")

    floats = np.frombuffer(payload, dtype=">f4")  # big-endian float32
    bins = int(bins_a)  # in your file, both are 104

    if bins <= 0 or floats.size % bins != 0:
        raise RuntimeError(f"advanceddata shape mismatch: bins={bins}, floats={floats.size}, head=({bins_a},{bins_c})")

    frames = floats.size // bins
    return floats.reshape(frames, bins)
