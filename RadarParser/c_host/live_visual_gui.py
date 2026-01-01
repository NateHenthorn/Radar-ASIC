import sys, re, time, threading, queue
import numpy as np

# --- GUI (tkinter) ---
import tkinter as tk
from tkinter import ttk

# --- Optional: check COM port presence/openability ---
try:
    import serial
    import serial.tools.list_ports
except Exception:
    serial = None

# --- Matplotlib ---
import matplotlib
import matplotlib.pyplot as plt


LINE_RE = re.compile(
    r"^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9eE\+\-\.]+)\s*$"
)

# ---- knobs ----
PORT = "COM3"
RX_PICK = 1          # set to None to accept all RX; start with 1 to avoid mixing
SAMPLES_PER_CHIRP = 64
N_RANGE = 128
WATERFALL_FRAMES = 200
DB_MIN, DB_MAX = -60.0, 0.0

# ---- DSP helpers ----
def hann(n: int) -> np.ndarray:
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    k = np.arange(n, dtype=np.float32)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / (n - 1))

W_RANGE = hann(SAMPLES_PER_CHIRP).astype(np.float32)


class LiveApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Distance2GoL Live Visualizer")

        # Status vars
        self.var_backend = tk.StringVar(value=f"matplotlib backend: {matplotlib.get_backend()}")
        self.var_port = tk.StringVar(value="COM3: (checking...)")
        self.var_stream = tk.StringVar(value="Stream: stopped")
        self.var_rate = tk.StringVar(value="rate: 0 lines/s")
        self.var_frames = tk.StringVar(value="frames: 0  last_frame: -")

        # Layout
        frm = ttk.Frame(self.root, padding=12)
        frm.grid(row=0, column=0, sticky="nsew")

        ttk.Label(frm, textvariable=self.var_backend).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
        ttk.Label(frm, textvariable=self.var_port).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 6))
        ttk.Label(frm, textvariable=self.var_stream).grid(row=2, column=0, columnspan=3, sticky="w", pady=(0, 6))
        ttk.Label(frm, textvariable=self.var_rate).grid(row=3, column=0, columnspan=3, sticky="w", pady=(0, 6))
        ttk.Label(frm, textvariable=self.var_frames).grid(row=4, column=0, columnspan=3, sticky="w", pady=(0, 10))

        self.btn_start = ttk.Button(frm, text="Start", command=self.start_stream)
        self.btn_start.grid(row=5, column=0, sticky="ew", padx=(0, 8))

        self.btn_stop = ttk.Button(frm, text="Stop", command=self.stop_stream, state="disabled")
        self.btn_stop.grid(row=5, column=1, sticky="ew", padx=(0, 8))

        self.btn_quit = ttk.Button(frm, text="Quit", command=self.quit)
        self.btn_quit.grid(row=5, column=2, sticky="ew")

        frm.columnconfigure(0, weight=1)
        frm.columnconfigure(1, weight=1)
        frm.columnconfigure(2, weight=1)

        # Stream thread state
        self.running = False
        self.q = queue.Queue(maxsize=5000)
        self.reader_thread = None

        # For parsing + DSP
        self.cur_frame = None
        self.I_buf = {}  # key=(chirp, sample)
        self.Q_buf = {}
        self.wf = []
        self.frames_done = 0
        self.last_frame_seen = None

        # Rate tracking
        self._lines_in_window = 0
        self._t_rate = time.time()

        # Plot setup
        plt.ion()
        self.fig, self.ax = plt.subplots()
        self.im = None
        self.cbar = None
        self.ax.set_title("Live Range Waterfall (press Start)")
        self.ax.set_xlabel("Range bin")
        self.ax.set_ylabel("History (newest at top)")
        self.fig.show()

        # Periodic GUI update loops
        self.root.after(250, self.poll_port_status)
        self.root.after(50, self.consume_queue)
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    # --- COM port status ---
    def poll_port_status(self):
        status = self.check_com_port(PORT)
        self.var_port.set(status)
        self.root.after(500, self.poll_port_status)

    def check_com_port(self, port: str) -> str:
        if serial is None:
            return f"{port}: pyserial not installed (pip install pyserial)"
        ports = [p.device for p in serial.tools.list_ports.comports()]
        if port not in ports:
            return f"{port}: NOT PRESENT (device not enumerated)"
        # try opening quickly (non-blocking check)
        try:
            s = serial.Serial(port=port, baudrate=115200, timeout=0.1)
            s.close()
            return f"{port}: present (openable)"
        except Exception as e:
            return f"{port}: present (NOT openable: {e.__class__.__name__})"

    # --- Stream control ---
    def start_stream(self):
        if self.running:
            return
        self.running = True
        self.var_stream.set("Stream: running (reading stdin)")
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")

        # Start background reader that reads stdin continuously and pushes lines to queue
        self.reader_thread = threading.Thread(target=self.reader_loop, daemon=True)
        self.reader_thread.start()

    def stop_stream(self):
        self.running = False
        self.var_stream.set("Stream: stopping...")
        self.btn_stop.configure(state="disabled")
        self.btn_start.configure(state="normal")

    def quit(self):
        self.running = False
        try:
            self.root.destroy()
        except Exception:
            pass
        try:
            plt.close("all")
        except Exception:
            pass

    # --- Reader thread ---
    def reader_loop(self):
        # Read bytes; decode safely
        while self.running:
            b = sys.stdin.buffer.readline()
            if not b:
                # EOF
                self.root.after(0, lambda: self.var_stream.set("Stream: EOF on stdin (producer stopped)"))
                self.running = False
                self.root.after(0, lambda: self.btn_stop.configure(state="disabled"))
                self.root.after(0, lambda: self.btn_start.configure(state="normal"))
                return
            try:
                line = b.decode("utf-8", errors="ignore").strip()
            except Exception:
                continue
            if not line:
                continue
            try:
                self.q.put_nowait(line)
            except queue.Full:
                # drop if overwhelmed
                pass

    # --- Consume queue on GUI thread ---
    def consume_queue(self):
        # Process a chunk each tick to keep UI responsive
        processed = 0
        while processed < 2000:
            try:
                line = self.q.get_nowait()
            except queue.Empty:
                break

            m = LINE_RE.match(line)
            if not m:
                continue

            frame = int(m.group(1))
            chirp = int(m.group(2))
            rx    = int(m.group(3))
            adc   = int(m.group(4))
            sample= int(m.group(5))
            val   = float(m.group(6))
            if not np.isfinite(val):
                continue

            if RX_PICK is not None and rx != RX_PICK:
                continue

            self._lines_in_window += 1
            self.last_frame_seen = frame

            if self.cur_frame is None:
                self.cur_frame = frame

            if frame != self.cur_frame:
                self.finalize_frame(self.cur_frame)
                self.frames_done += 1
                self.I_buf.clear()
                self.Q_buf.clear()
                self.cur_frame = frame

            key = (chirp, sample)
            if adc == 0:
                self.I_buf[key] = val
            elif adc == 1:
                self.Q_buf[key] = val

            processed += 1

        # Update rate once per second
        now = time.time()
        if now - self._t_rate >= 1.0:
            self.var_rate.set(f"rate: {self._lines_in_window} lines/s")
            self._lines_in_window = 0
            self._t_rate = now

        self.var_frames.set(f"frames: {self.frames_done}  last_frame: {self.last_frame_seen}")

        self.root.after(20, self.consume_queue)

    # --- DSP + plot ---
    def finalize_frame(self, frame_id: int):
        chirps = sorted({c for (c, s) in self.I_buf.keys()})
        if not chirps:
            return

        C = max(chirps) + 1
        S = SAMPLES_PER_CHIRP

        I = np.zeros((C, S), dtype=np.float32)
        Q = np.zeros((C, S), dtype=np.float32)

        for (c, s), v in self.I_buf.items():
            if 0 <= c < C and 0 <= s < S:
                I[c, s] = v
        for (c, s), v in self.Q_buf.items():
            if 0 <= c < C and 0 <= s < S:
                Q[c, s] = v

        iq = ((I + 1j * Q) * W_RANGE[None, :]).astype(np.complex64)
        rng = np.fft.fft(iq, n=N_RANGE, axis=1)
        prof = np.mean(np.abs(rng), axis=0).astype(np.float32)
        prof = prof[: (N_RANGE // 2)]

        eps = 1e-6
        prof_db = 20.0 * np.log10(np.maximum(prof, eps))
        prof_db = np.clip(prof_db, DB_MIN, DB_MAX)

        self.wf.append(prof_db)
        if len(self.wf) > WATERFALL_FRAMES:
            self.wf = self.wf[-WATERFALL_FRAMES:]

        img = np.vstack(self.wf)

        if self.im is None:
            self.im = self.ax.imshow(
                img,
                aspect="auto",
                origin="upper",
                interpolation="nearest",
                vmin=DB_MIN,
                vmax=DB_MAX,
            )
            self.cbar = self.fig.colorbar(self.im, ax=self.ax, label="dB")
        else:
            self.im.set_data(img)

        self.ax.set_title(f"Live Range Waterfall (RX={RX_PICK}) — frame {frame_id}")
        self.fig.canvas.draw_idle()
        plt.pause(0.001)


def main():
    app = LiveApp()
    app.root.mainloop()


if __name__ == "__main__":
    main()
