from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Tuple

import numpy as np


def _read_u32_be(b: bytes, off: int) -> int:
    return struct.unpack_from(">I", b, off)[0]


def _read_f32_be(b: bytes, off: int) -> float:
    return struct.unpack_from(">f", b, off)[0]


def parse_ifrb_header(bin_path: Path) -> dict[str, Any]:
    b = bin_path.read_bytes()
    if len(b) < 16:
        raise RuntimeError("File too small to be IFRB.")

    if b[:4] != b"IFRB":
        raise RuntimeError(f"Not IFRB. magic={b[:4]!r}")

    version = _read_f32_be(b, 4)
    header_len = _read_u32_be(b, 8)

    if header_len < 32 or header_len > 4096 or len(b) < header_len:
        raise RuntimeError(f"Bad header_len={header_len}")

    rx_count = _read_u32_be(b, 0x10)
    tx_count = _read_u32_be(b, 0x14)
    chirps_per_frame = _read_u32_be(b, 0x40)
    samples_per_chirp = _read_u32_be(b, 0x44)

    return {
        "magic": "IFRB",
        "version": float(version),
        "header_len": int(header_len),
        "rx_count": int(rx_count),
        "tx_count": int(tx_count),
        "chirps_per_frame": int(chirps_per_frame),
        "samples_per_chirp": int(samples_per_chirp),
    }


def load_ifrb_iq(bin_path: Path) -> Tuple[np.ndarray, dict[str, Any]]:
    """
    Returns:
      iq: complex64 array [F, C, S, RX]
      hdr: dict with reshape params
    """
    hdr = parse_ifrb_header(bin_path)
    b = bin_path.read_bytes()

    header_len = hdr["header_len"]
    chirps = hdr["chirps_per_frame"]
    samples = hdr["samples_per_chirp"]
    rx = hdr["rx_count"]

    payload = b[header_len:]
    raw = np.frombuffer(payload, dtype="<i2")  # int16 little-endian

    vals_per_sample = 2  # I,Q
    per_frame = chirps * samples * rx * vals_per_sample

    rem = raw.size % per_frame
    if rem != 0:
        raw = raw[: raw.size - rem]

    frames = raw.size // per_frame

    # In your original: payload stored as [F, C, RX, S, IQ], then transpose -> [F, C, S, RX, IQ]
    data = raw.reshape(frames, chirps, rx, samples, vals_per_sample)
    data = data.transpose(0, 1, 3, 2, 4)  # [F,C,S,RX,IQ]

    Q = data[..., 0].astype(np.float32)
    I = data[..., 1].astype(np.float32)
    iq = (I + 1j * Q).astype(np.complex64)

    return iq, hdr
