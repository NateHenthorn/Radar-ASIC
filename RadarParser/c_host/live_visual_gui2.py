import os, sys, re, time, threading, queue, subprocess
import numpy as np
import tkinter as tk
from tkinter import ttk

# Optional COM port presence check
try:
    import serial
    import serial.tools.list_ports
except Exception:
    serial = None

import matplotlib
import matplotlib.pyplot as plt

LINE_RE = re.compile(r"^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9eE\+\-\.]+)\s*$")

# ----------------- knobs -----------------
PORT = "COM3"
RX_PICK = 1          # start with 1 (avoid mixing). Try 2 later. Or implement multi-RX properly.
SAMPLES_PER_CHIRP = 64
N_RANGE = 128
WATERFALL_FRAMES = 200
DB_MIN, DB_MAX = -60.0, 0.0

# Path to d2gl_basics.exe:
# If you run this script from build_ninja, "./d2gl_basics.exe" will work.
D2GL_EXE = r".\d2gl_basics.exe"
# ----------------------------------------

def hann(n: int) -> np.ndarray:
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    k = np.arange(n, dtype=np.float32)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / (n - 1))

W_RANGE = hann(SAMPLES_PER_CHIRP).astype(np.float32)


class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Distance2GoL Live Visualizer (Start launches radar)")

        self.var_backend = tk.StringVar(value=f"matplotlib backend: {matplotlib.get_backend()}")
        self.var_port = tk.StringVar(value="COM3: (not checked yet)")
        self.var_state = tk.StringVar(value="State: idle (click Start)")
        self.var_rate = tk.StringVar(value="rate: 0 lines/s")
        self.var_frames = tk.StringVar(value="frames: 0  last_frame: -")
        self.var_proc = tk.StringVar(value="process: not running")

        frm = ttk.Frame(self.root, padding=12)
        frm.grid(row=0, column=0, sticky="nsew")

        ttk.Label(frm, textvariable=self.var_backend).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
        ttk.Label(frm, textvariable=self.var_port).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 6))
        ttk.Label(frm, textvariable=self.var_proc).grid(row=2, column=0, columnspan=3, sticky="w", pady=(0, 6))
        ttk.Label(frm, textvariable=self.var_state).grid(row=3, column=0, columnspan=3, sticky="w", pady=(0, 6))
        ttk.Label(frm, textvariable=self.var_rate).grid(row=4, column=0, columnspan=3, sticky="w", pady=(0, 6))
        ttk.Label(frm, textvariable=self.var_frames).grid(row=5, column=0, columnspan=3, sticky="w", pady=(0, 10))

        self.btn_start = ttk.Button(frm, text="Start", command=self.start)
        self.btn_start.grid(row=6, column=0, sticky="ew", padx=(0, 8))
        self.btn_stop = ttk.Button(frm, text="Stop", command=self.stop, state="disabled")
        self.btn_stop.grid(row=6, column=1, sticky="ew", padx=(0, 8))
        self.btn_quit = ttk.Button(frm, text="Quit", command=self.quit)
        self.btn_quit.grid(row=6, column=2, sticky="ew")

        frm.columnconfigure(0, weight=1)
        frm.columnconfigure(1, weight=1)
        frm.columnconfigure(2, weight=1)

        # Matplotlib window (create immediately)
        plt.ion()
        self.fig, self.ax = plt.subplots()
        self.im = None
        self.cbar = None
        self.ax.set_title("Live Range Waterfall (idle)")
        self.ax.set_xlabel("Range bin")
        self.ax.set_ylabel("History (newest at top)")
        self.fig.show()
        plt.pause(0.1)

        # Streaming / process state
        self.proc = None
        self.running = False
        self.q = queue.Queue(maxsize=20000)

        self.cur_frame = None
        self.I_buf = {}
        self.Q_buf = {}
        self.wf = []
        self.frames_done = 0
        self.last_frame_seen = None

        self._lines_in_window = 0
        self._t_rate = time.time()

        # Start periodic tasks AFTER UI is visible
        self.root.after(250, self.poll_port)
        self.root.after(20, self.consume_queue)
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    # --------- COM port status (non-blocking UI) ----------
    def poll_port(self):
        self.var_port.set(self.check_com_port(PORT))
        self.root.after(500, self.poll_port)

    def check_com_port(self, port: str) -> str:
        if serial is None:
            return f"{port}: pyserial not installed (optional) — pip install pyserial"
        ports = [p.device for p in serial.tools.list_ports.comports()]
        if port not in ports:
            return f"{port}: NOT PRESENT"
        try:
            s = serial.Serial(port=port, baudrate=115200, timeout=0.1)
            s.close()
            return f"{port}: present (openable)"
        except Exception as e:
            return f"{port}: present (NOT openable: {e.__class__.__name__})"

    # --------- Start/Stop ----------
    def start(self):
        if self.running:
            return

        exe = D2GL_EXE
        if not os.path.exists(exe):
            self.var_state.set(f"State: ERROR — cannot find {exe}. Run from build_ninja or set D2GL_EXE full path.")
            return

        self.var_state.set("State: starting radar process...")
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")

        # Launch radar process
        try:
            self.proc = subprocess.Popen(
                [exe, PORT],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,              # unbuffered pipes
            )
        except Exception as e:
            self.var_state.set(f"State: ERROR launching process: {e}")
            self.btn_start.configure(state="normal")
            self.btn_stop.configure(state="disabled")
            return

        self.running = True
        self.var_proc.set(f"process: running (pid={self.proc.pid})")
        self.var_state.set("State: running — reading CSV from radar stdout")

        # Reader threads (stdout CSV + stderr logs)
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def stop(self):
        self.var_state.set("State: stopping...")
        self.running = False
        self.btn_stop.configure(state="disabled")
        self.btn_start.configure(state="normal")

        if self.proc is not None:
            try:
                self.proc.terminate()
            except Exception:
                pass
            self.proc = None
        self.var_proc.set("process: not running")

    def quit(self):
        self.stop()
        try:
            self.root.destroy()
        except Exception:
            pass
        try:
            plt.close("all")
        except Exception:
            pass

    # --------- Readers ----------
    def _read_stdout(self):
        # Reads CSV lines from radar stdout and pushes to queue.
        while self.running and self.proc and self.proc.stdout:
            b = self.proc.stdout.readline()
            if not b:
                break
            line = b.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            try:
                self.q.put_nowait(line)
            except queue.Full:
                pass

        # Process ended
        self.root.after(0, lambda: self.var_state.set("State: radar stdout ended (process stopped?)"))
        self.root.after(0, self.stop)

    def _read_stderr(self):
        # Watches stderr for connection OK/Failed and shows it in status
        ok_seen = False
        while self.running and self.proc and self.proc.stderr:
            b = self.proc.stderr.readline()
            if not b:
                break
            s = b.decode("utf-8", errors="ignore").strip()
            if not s:
                continue

            if "Trying to open COM port" in s:
                self.root.after(0, lambda txt=s: self.var_state.set(f"State: {txt}"))
            if "Failed" in s and "COM port" in s:
                self.root.after(0, lambda: self.var_state.set("State: COM open FAILED (move/uncover board)"))
            if "OK." in s and "COM port" in s and not ok_seen:
                ok_seen = True
                self.root.after(0, lambda: self.var_state.set("State: COM open OK — waiting for CSV..."))

    # --------- Consume + DSP ----------
    def consume_queue(self):
        # Consume a chunk each tick
        processed = 0
        while processed < 4000:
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

        # Update status once per second
        now = time.time()
        if now - self._t_rate >= 1.0:
            self.var_rate.set(f"rate: {self._lines_in_window} lines/s")
            self._lines_in_window = 0
            self._t_rate = now

        self.var_frames.set(f"frames: {self.frames_done}  last_frame: {self.last_frame_seen}")

        self.root.after(20, self.consume_queue)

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
                img, aspect="auto", origin="upper", interpolation="nearest",
                vmin=DB_MIN, vmax=DB_MAX
            )
            self.cbar = self.fig.colorbar(self.im, ax=self.ax, label="dB")
        else:
            self.im.set_data(img)

        self.ax.set_title(f"Live Range Waterfall (RX={RX_PICK}) — frame {frame_id}")
        self.fig.canvas.draw_idle()
        plt.pause(0.001)


def main():
    app = App()
    app.root.mainloop()

if __name__ == "__main__":
    main()
