from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import struct
import time

# ---------- Common framing ----------
# You MUST match your device's framing. This is a safe default pattern:
# [MAGIC 4 bytes][payload_len uint32][frame_idx uint32][payload...]
MAGIC = b"IFRB"

@dataclass
class LiveFrame:
    frame_idx: int
    iq_bytes: bytes
    t_wall: float  # time.time() capture timestamp (or perf_counter)


class FrameFramer:
    """Accumulates bytes and yields complete LiveFrame objects."""
    def __init__(self):
        self.buf = bytearray()

    def push(self, data: bytes) -> None:
        self.buf.extend(data)

    def try_pop(self) -> Optional[LiveFrame]:
        # Need at least header
        if len(self.buf) < 16:
            return None

        # Find MAGIC aligned (robust against byte slips)
        mpos = self.buf.find(MAGIC)
        if mpos < 0:
            # keep last 3 bytes in case MAGIC spans chunks
            if len(self.buf) > 3:
                del self.buf[:-3]
            return None
        if mpos > 0:
            del self.buf[:mpos]

        if len(self.buf) < 16:
            return None

        # Header: MAGIC(4) + payload_len(4) + frame_idx(4) + reserved(4)
        _, payload_len, frame_idx, _reserved = struct.unpack_from("<4sIII", self.buf, 0)
        total = 16 + payload_len
        if payload_len > 200_000_000:
            # sanity guard
            del self.buf[:4]
            return None
        if len(self.buf) < total:
            return None

        payload = bytes(self.buf[16:total])
        del self.buf[:total]
        return LiveFrame(frame_idx=frame_idx, iq_bytes=payload, t_wall=time.time())


# ---------- Case A: USB Serial (CDC) ----------
class SerialFrameSource:
    def __init__(self, port: str, baud: int = 921600, timeout: float = 0.1):
        import serial  # pyserial
        self.ser = serial.Serial(port=port, baudrate=baud, timeout=timeout)
        self.framer = FrameFramer()

    def read_frame(self) -> LiveFrame:
        while True:
            chunk = self.ser.read(4096)
            if chunk:
                self.framer.push(chunk)
                fr = self.framer.try_pop()
                if fr is not None:
                    return fr


# ---------- Case B: USB bulk endpoint ----------
class UsbBulkFrameSource:
    """
    Reads from a bulk IN endpoint using pyusb.
    You need VID/PID and endpoint address once identified.
    """
    def __init__(self, vid: int, pid: int, ep_in: int, interface: int = 0, packet_size: int = 16384):
        import usb.core
        import usb.util

        self.dev = usb.core.find(idVendor=vid, idProduct=pid)
        if self.dev is None:
            raise RuntimeError(f"USB device {vid:04x}:{pid:04x} not found")

        # On Windows, you typically need WinUSB/libusbK driver (Zadig) for pyusb to work.
        self.dev.set_configuration()
        self.cfg = self.dev.get_active_configuration()
        self.intf = self.cfg[(interface, 0)]

        # Detach kernel driver if needed (usually Linux/macOS)
        try:
            if self.dev.is_kernel_driver_active(interface):
                self.dev.detach_kernel_driver(interface)
        except Exception:
            pass

        self.ep = None
        for e in self.intf.endpoints():
            if e.bEndpointAddress == ep_in:
                self.ep = e
                break
        if self.ep is None:
            raise RuntimeError(f"Endpoint 0x{ep_in:02x} not found on interface {interface}")

        self.packet_size = packet_size
        self.framer = FrameFramer()

    def read_frame(self) -> LiveFrame:
        while True:
            data = self.dev.read(self.ep.bEndpointAddress, self.packet_size, timeout=1000)
            if data:
                self.framer.push(bytes(data))
                fr = self.framer.try_pop()
                if fr is not None:
                    return fr
