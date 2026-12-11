"""Opt processes out of Windows power throttling (EcoQoS).

Windows 11 on hybrid CPUs (the i5-12600KF: 6 performance + 4 efficiency cores) may decide that a
process without a visible window is background work and run it at "efficiency" QoS: slower clocks
and efficiency cores. Found 2026-11-15: from some point on (13:30) the whole training tree ran this
way and self-play dropped from ~396 to ~275-320 games/min; the inference server's single Python
thread was ~25% slower per batch. SetProcessInformation(ProcessPowerThrottling) with
ControlMask = EXECUTION_SPEED and StateMask = 0 tells Windows to always run the process at full
speed. Per process only, no system setting is changed. No-op on other platforms."""

import sys

_PROCESS_POWER_THROTTLING = 4  # PROCESS_INFORMATION_CLASS ProcessPowerThrottling
_EXECUTION_SPEED = 0x1
_ACCESS = 0x0200 | 0x0400  # PROCESS_SET_INFORMATION | PROCESS_QUERY_INFORMATION


def _api():
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.GetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    return ctypes, k, State


def set_full_speed(pid=None):
    """Always-full-speed for process pid (default: this process). True if Windows accepted it."""
    if sys.platform != "win32":
        return False
    import os
    ctypes, k, State = _api()
    h = k.OpenProcess(_ACCESS, False, pid or os.getpid())
    if not h:
        return False
    try:
        s = State(1, _EXECUTION_SPEED, 0)
        return bool(k.SetProcessInformation(h, _PROCESS_POWER_THROTTLING, ctypes.byref(s), ctypes.sizeof(s)))
    finally:
        k.CloseHandle(h)


def state(pid=None):
    """(ControlMask, StateMask) of a process: (1, 0) = always full speed, (0, 0) = Windows decides."""
    if sys.platform != "win32":
        return None
    import os
    ctypes, k, State = _api()
    h = k.OpenProcess(_ACCESS, False, pid or os.getpid())
    if not h:
        return None
    try:
        s = State(1, 0, 0)
        if not k.GetProcessInformation(h, _PROCESS_POWER_THROTTLING, ctypes.byref(s), ctypes.sizeof(s)):
            return None
        return s.ControlMask, s.StateMask
    finally:
        k.CloseHandle(h)


if __name__ == "__main__":
    # check: python full_speed.py -> this process before/after, and whether a child inherits it
    import subprocess
    print("before", state())
    print("set", set_full_speed(), "after", state())
    child = subprocess.run([sys.executable, "-c", "import full_speed; print(full_speed.state())"],
                           capture_output=True, text=True, cwd=__import__("os").path.dirname(__file__) or ".")
    print("child (inherited?)", child.stdout.strip())
