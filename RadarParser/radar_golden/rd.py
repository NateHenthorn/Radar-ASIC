from __future__ import annotations

import numpy as np

from radar_golden.meta import RadarMeta


def _hann(n: int) -> np.ndarray:
    return np.hanning(n).astype(np.float32)


def rd_power(iq: np.ndarray, frame: int, rx: int, meta: RadarMeta) -> np.ndarray:
    """
    Deterministic RD power map (linear power), frozen FFT sizes:
      - Range: 64 -> N_range (default 128)
      - Doppler: 10 -> N_dopp (default 16)

    Inputs:
      iq: [F,C,S,RX] complex64
    Returns:
      P: [D,R] float32, where:
        D = meta.N_dopp
        R = meta.N_range//2 + 1
      Doppler axis is fftshifted
    """
    x = iq[frame, :, :, rx]  # [C,S]
    C, S = x.shape

    if meta.N_range < S:
        raise ValueError(f"N_range={meta.N_range} must be >= samples_per_chirp={S}")
    if meta.N_dopp < C:
        raise ValueError(f"N_dopp={meta.N_dopp} must be >= chirps_per_frame={C}")

    # DC remove per chirp
    x = x - np.mean(x, axis=1, keepdims=True)

    # Windows on native lengths
    w_range = _hann(S)               # length 64
    w_dopp = _hann(C)                # length 10

    # Range FFT with zero-pad to N_range
    xw = x * w_range[None, :]
    Xr_full = np.fft.fft(xw, n=meta.N_range, axis=1)  # [C, N_range]
    R = meta.N_range // 2 + 1
    Xr = Xr_full[:, :R]  # keep positive half [C,R]

    # Doppler FFT across chirps with zero-pad to N_dopp
    Xr_w = Xr * w_dopp[:, None]
    Xrd = np.fft.fft(Xr_w, n=meta.N_dopp, axis=0)     # [D,R]
    Xrd = np.fft.fftshift(Xrd, axes=0)

    # Power
    P = (Xrd.real * Xrd.real + Xrd.imag * Xrd.imag).astype(np.float32)
    return P
