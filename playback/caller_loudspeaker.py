"""Read the active communication route from the USB-connected caller phone."""

import os
from pathlib import Path
import re
import shutil
import subprocess
from threading import Event, Thread


CALL_MODE = re.compile(r"^[ \t]*- Actual mode = (?:MODE_IN_CALL|MODE_IN_COMMUNICATION)[ \t]*$", re.M)
ACTIVE_OUTPUT = re.compile(
    r"^[ \t]*Active communication device:[ \t]+AudioDeviceAttributes:[ \t]+role:output[ \t]+type:([\w-]+)",
    re.M,
)
LOUDSPEAKERS = {"speaker", "speaker_safe"}
PERSONAL_OUTPUTS = {"earpiece", "headset", "headphone", "bt_sco_hs", "bt_a2dp_hp", "usb_headset", "ble_headset"}


def android_speaker_route(dump):
    if not CALL_MODE.search(dump):
        return None
    match = ACTIVE_OUTPUT.search(dump)
    device = match[1] if match else None
    if device in LOUDSPEAKERS:
        return True
    if device in PERSONAL_OUTPUTS:
        return False
    return None


def find_adb():
    executable = shutil.which("adb")
    if executable:
        return executable
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        path = Path(local_app_data) / "Android" / "Sdk" / "platform-tools" / "adb.exe"
        if path.is_file():
            return str(path)
    return None


def read_usb_call_route(adb):
    # Keep only the mode and route type, leaving device names and addresses on the phone.
    command = ("dumpsys -t 2 audio | grep -oE "
               "'^[[:space:]]*(- Actual mode = MODE_[A-Z_]+|Active communication device:"
               "[[:space:]]+AudioDeviceAttributes:[[:space:]]+role:output[[:space:]]+type:[[:alnum:]_-]+)'")
    try:
        result = subprocess.run(
            [adb, "-d", "shell", command], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding="utf-8", errors="replace", timeout=2.5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return android_speaker_route(result.stdout) if result.returncode == 0 else None


class AndroidRouteMonitor:
    def __init__(self, on_change):
        self.stop_event = Event()
        Thread(target=self.run, args=(on_change,), name="caller-audio-route", daemon=True).start()

    def run(self, on_change):
        adb = find_adb()
        if not adb:
            return
        previous = None
        while not self.stop_event.is_set():
            route = read_usb_call_route(adb)
            if route is not previous and not self.stop_event.is_set():
                on_change(route)
                previous = route
            if self.stop_event.wait(1):
                break

    def close(self):
        self.stop_event.set()
