import time
import threading
import binascii
import serial

REAL_PORT = r"\\.\COM3"
VIRT_PORT = r"\\.\COM41"    # the other side of the com0com pair
BAUD = 921600          # set this to whatever the GUI uses

def pump(src: serial.Serial, dst: serial.Serial, tag: str):
    while True:
        b = src.read(4096)
        if b:
            # log hex (trim if huge)
            hx = binascii.hexlify(b).decode()
            if len(hx) > 400:
                hx = hx[:400] + "..."
            print(f"{tag} {len(b):5d}  {hx}")
            dst.write(b)

def main():
    # Open real device
    real = serial.Serial(
        REAL_PORT,
        BAUD,
        timeout=0.01,
        rtscts=False,
        dsrdtr=False,
    )
    # Common “connected” lines; many devices want DTR asserted
    real.dtr = True
    real.rts = True

    # Open virtual side the GUI is NOT using
    virt = serial.Serial(
        VIRT_PORT,
        BAUD,
        timeout=0.01,
        rtscts=False,
        dsrdtr=False,
    )
    virt.dtr = True
    virt.rts = True

    print(f"[proxy] GUI<->{VIRT_PORT}  <==>  device<->{REAL_PORT}  baud={BAUD}")
    print("[proxy] Logs show GUI->DEV as TX> and DEV->GUI as RX<")

    t1 = threading.Thread(target=pump, args=(virt, real, "TX>"), daemon=True)
    t2 = threading.Thread(target=pump, args=(real, virt, "RX<"), daemon=True)
    t1.start()
    t2.start()

    while True:
        time.sleep(1)

if __name__ == "__main__":
    main()
