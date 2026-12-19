"""Stop Windows from going to sleep while long downloads/analyses run. Does not change any power
settings: the request only lasts while this process is alive.
  python scripts/keep_awake.py [hours]      (default 6)
"""
import ctypes, sys, time

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
hours = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
if sys.platform != "win32":
    sys.exit("Windows only")
ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
print(f"Keeping the system awake for up to {hours} h (close this to stop)", flush=True)
end = time.time() + hours * 3600
while time.time() < end:
    time.sleep(30)
ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
