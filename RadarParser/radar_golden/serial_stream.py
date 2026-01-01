from __future__ import annotations

import argparse
import struct
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import serial

MAGIC = b"IFRB"

@dataclass
class LiveFrame:
    frame_idx: int
    payload: bytes
    t_wall: float


class FramerIFRB:
    """
    Robust framer:
      - finds MAGIC
      - reads a fixed 16-byte header
      - extracts payload_len and frame_idx
      - yields complete frames
    Header format assumption (matches what we used earlier):
        <4s I I I  -> magic, payload_len, frame_idx, reserved
    If your device differs, we’ll tweak these 16 bytes once we sniff.
    """
    def __init__(self):
        self.buf = bytearray()

    def push(self, b: bytes) -> None:
        self.buf.extend(b)

    def try_pop(self) -> Optional[LiveFrame]:
        if len(self.buf) < 16:
            return None

        mpos = self.buf.find(MAGIC)
        if mpos < 0:
            # keep tail for MAGIC overlap
            if len(self.buf) > 3:
                del self.buf[:-3]
            return None
        if mpos > 0:
            del self.buf[:mpos]

        if len(self.buf) < 16:
            return None

        magic, payload_len, frame_idx, reserved = struct.unpack_from("<4sIII", self.buf, 0)
        if magic != MAGIC:
            del self.buf[:4]
            return None

        if payload_len > 500_000_000:
            # sanity guard against bad parse
            del self.buf[:4]
            return None

        total = 16 + payload_len
        if len(self.buf) < total:
            return None

        payload = bytes(self.buf[16:total])
        del self.buf[:total]
        return LiveFrame(frame_idx=frame_idx, payload=payload, t_wall=time.time())


def decode_iq_payload_int16_iq(
    payload: bytes,
    chirps: int,
    samples: int,
    rx: int,
) -> np.ndarray:
    """
    Assumes payload is interleaved int16 IQ, little-endian:
      [I0,Q0, I1,Q1, ...] for each sample, chirp, rx (ordering TBD).
    This is the *most common* for simple CDC streams.

    Returns complex64 array of shape (chirps, samples, rx).
    """
    # total int16 count expected:
    n_cplx = chirps * samples * rx
    n_i16 = 2 * n_cplx
    data = np.frombuffer(payload, dtype="<i2", count=n_i16)
    if data.size != n_i16:
        raise ValueError(f"payload too short: got int16={data.size}, expected={n_i16}")

    iq = data.astype(np.float32).view(np.complex64)  # pairs -> complex
    # NOTE: view trick depends on contiguous pairs; this works with float32 complex if arranged.
    # If you prefer explicit: iq = data[0::2] + 1j*data[1::2]
    iq = (data[0::2].astype(np.float32) + 1j * data[1::2].astype(np.float32)).astype(np.complex64)

    # Reshape guess: chirp-major, sample-major, rx-minor
    # If your ordering is different, we’ll swap/reshape once we test.
    return iq.reshape(chirps, samples, rx)


def hexdump(b: bytes, width: int = 16) -> str:
    out = []
    for i in range(0, len(b), width):
        chunk = b[i:i+width]
        hexs = " ".join(f"{x:02X}" for x in chunk)
        out.append(hexs)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--timeout", type=float, default=0.1)
    ap.add_argument("--sniff", action="store_true", help="print framing info only")
    ap.add_argument("--chirps", type=int, default=10)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--rx", type=int, default=2)
    args = ap.parse_args()

    ser = serial.Serial(port=args.port, baudrate=args.baud, timeout=args.timeout)
    framer = FramerIFRB()

    print(f"[serial] port={args.port} baud={args.baud}")
    print("[hint] If nothing prints, try a different baud rate or check the device is streaming.")

    while True:
        chunk = ser.read(4096)
        if not chunk:
            continue
        framer.push(chunk)
        while True:
            fr = framer.try_pop()
            if fr is None:
                break

            if args.sniff:
                buf = ser.read(4096)
                if buf:
                    print(hexdump(buf[:128]))  # print first 128 bytes so it doesn't spam

                print(f"[frame] idx={fr.frame_idx} payload_bytes={len(fr.payload)} t={fr.t_wall:.3f}")
                # also show first few bytes for format discovery
                head = fr.payload[:32]
                print(f"        payload_head={head.hex(' ')}")
                continue

            iq = decode_iq_payload_int16_iq(fr.payload, args.chirps, args.samples, args.rx)
            print(f"[frame] idx={fr.frame_idx} iq_shape={iq.shape} iq0={iq[0,0,0]!r}")


if __name__ == "__main__":
    main()
