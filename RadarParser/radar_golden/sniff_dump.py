@'
import time, serial, binascii

PORT = "COM3"
BAUD = 921600

POKES = [b"\r\n", b"?", b"help\r\n", b"start\r\n", b"START\r\n", b"start\n", b"START\n"]

ser = serial.Serial(PORT, BAUD, timeout=0.05)
ser.dtr = False; ser.rts = False; time.sleep(0.2)
ser.dtr = True;  ser.rts = True;  time.sleep(0.2)
ser.reset_input_buffer()

print(f"[open] {PORT} baud={BAUD}")

for p in POKES:
    print("[tx]", p)
    ser.write(p)
    time.sleep(0.15)

print("[rx] reading 10s... (prints first 512 bytes + throughput)")
t0 = time.time()
last = t0
total = 0
buf = bytearray()

while time.time() - t0 < 10.0:
    b = ser.read(4096)
    if b:
        total += len(b)
        if len(buf) < 512:
            take = min(512 - len(buf), len(b))
            buf += b[:take]

    now = time.time()
    if now - last >= 0.5:
        rate = total / (now - t0)
        print(f"  {now-t0:4.1f}s bytes={total} rate={rate:8.1f} B/s")
        last = now

ser.close()

print("[done] total bytes:", total)
print("[head] len:", len(buf))
if buf:
    print("[hex]", binascii.hexlify(buf).decode())
    # also show as grouped bytes
    print("[hex grouped]")
    for i in range(0, len(buf), 16):
        chunk = buf[i:i+16]
        print(f"{i:04x}: " + " ".join(f"{x:02x}" for x in chunk))
else:
    print("(no bytes captured)")
'@ | Set-Content .\sniff_dump.py

python .\sniff_dump.py
