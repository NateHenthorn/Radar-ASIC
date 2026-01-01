import traceback
from ifxradarsdk.fmcw import DeviceFmcw
from ifxradarsdk.common.common_types import RadarSensor

PORT = "COM3"

candidates = [
    None,
    RadarSensor.BGT60TR13C,
]

for s in candidates:
    try:
        print(f"\nTrying DeviceFmcw(port={PORT!r}, sensor_type={s})")
        dev = DeviceFmcw(port=PORT, sensor_type=s) if s else DeviceFmcw(port=PORT)
        print("SUCCESS:", dev)
        dev.close()
        break
    except Exception as e:
        print("FAIL:", e)
        # uncomment for full details:
        # traceback.print_exc()
