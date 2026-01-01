# radar_golden/detections_io.py

import json
import struct
import time
from dataclasses import dataclass
from typing import List, BinaryIO, Iterator


DETC_MAGIC = 0x44544543  # "DETC"


@dataclass
class Detection:
    r_bin: int
    v_bin: int
    snr_db: float
    amp: int


@dataclass
class FrameDetections:
    frame_idx: int
    rx: int
    detections: List[Detection]
    t_us: int = 0


def write_jsonl(fp, frame: FrameDetections):
    if frame.t_us == 0:
        frame.t_us = int(time.time() * 1e6)

    obj = {
        "frame": frame.frame_idx,
        "t_us": frame.t_us,
        "rx": frame.rx,
        "detections": [
            {
                "r_bin": d.r_bin,
                "v_bin": d.v_bin,
                "snr_db": d.snr_db,
                "amp": d.amp,
            }
            for d in frame.detections
        ],
    }
    fp.write(json.dumps(obj) + "\n")


def write_detbin(fp: BinaryIO, frame: FrameDetections):
    if frame.t_us == 0:
        frame.t_us = int(time.time() * 1e6)

    # Header
    fp.write(
        struct.pack(
            "<I I Q H H I",
            DETC_MAGIC,
            frame.frame_idx,
            frame.t_us,
            len(frame.detections),
            frame.rx,
            0,
        )
    )

    # Records
    for d in frame.detections:
        snr_q = int(max(-32768, min(32767, d.snr_db * 256)))
        amp_u16 = int(max(0, min(65535, d.amp)))

        fp.write(
            struct.pack(
                "<H h h H",
                d.r_bin,
                d.v_bin,
                snr_q,
                amp_u16,
            )
        )


def read_detbin(fp: BinaryIO) -> Iterator[FrameDetections]:
    while True:
        hdr = fp.read(4 + 4 + 8 + 2 + 2 + 4)
        if len(hdr) < 24:
            break

        magic, frame_idx, t_us, n_det, rx, _ = struct.unpack(
            "<I I Q H H I", hdr
        )
        if magic != DETC_MAGIC:
            raise ValueError("Bad DETC magic")

        dets = []
        for _ in range(n_det):
            rec = fp.read(2 + 2 + 2 + 2)
            r_bin, v_bin, snr_q, amp = struct.unpack("<H h h H", rec)
            dets.append(
                Detection(
                    r_bin=r_bin,
                    v_bin=v_bin,
                    snr_db=snr_q / 256.0,
                    amp=amp,
                )
            )

        yield FrameDetections(
            frame_idx=frame_idx,
            rx=rx,
            detections=dets,
            t_us=t_us,
        )
