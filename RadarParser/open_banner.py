import time, serial, binascii

PORT="COM3"
BAUD=921600

def read_for(ser, seconds):
    end = time.time() + seconds
    buf = bytearray()
    while time.time() < end:
        b = ser.read(4096)
        if b:
            buf += b
    return bytes(buf)

ser = serial.Serial(PORT, BAUD, timeout=0.05)

print(f"[open] {PORT} baud={BAUD}")

# Read immediately after open (some devices talk right away)
rx0 = read_for(ser, 0.5)
print("[rx after open] bytes:", len(rx0))
if rx0:
    print("[hex]", binascii.hexlify(rx0).decode())

# Now do an explicit DTR/RTS toggle and read again
ser.dtr = False
ser.rts = False
time.sleep(0.2)
ser.dtr = True
ser.rts = True
time.sleep(0.05)

rx1 = read_for(ser, 1.0)
print("[rx after dtr/rts rise] bytes:", len(rx1))
if rx1:
    print("[hex]", binascii.hexlify(rx1).decode())

ser.close()
