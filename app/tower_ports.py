"""Which PATLITE tower belongs to which station, by USB port.

On the Jetson, hidapi names a tower `/dev/hidrawN`. That number depends on plug
order and boot (the touch panel is hidraw too), so it can't tell the left tower
from the right one after a reboot. The USB port it sits in (`1-2.1`) stays the
same, so the setting `tower_usb_path` saves the port and is resolved to the
current hid path at every (re)connect. Old saved `/dev/hidraw…` values still work.

Auto ("" saved): station n takes the n-th tower by USB port, skipping towers
another station picked by hand. A station never falls back to a tower that
belongs to another one. No Qt here.
"""

import json
import os
import re
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

SYS_HIDRAW = "/sys/class/hidraw"
_PORT = re.compile(r"^\d+-\d+(\.\d+)*$")  # "1-2", "1-2.1.4"; not "1-2.1:1.0" (an interface)

Tower = Tuple[str, str]  # (USB port, hid path)


def usb_port_of(hid_path: str, sys_root: str = SYS_HIDRAW) -> str:
    """The USB port of a hid path: "/dev/hidraw3" -> "1-2.1". Any other kind of
    path (libusb "0001:0005:00", Windows) is already stable: returned as is."""
    path = hid_path.decode() if isinstance(hid_path, bytes) else str(hid_path)
    if not path.startswith("/dev/hidraw"):
        return path
    real = os.path.realpath(os.path.join(sys_root, os.path.basename(path), "device"))
    ports = [part for part in real.split(os.sep) if _PORT.match(part)]
    return ports[-1] if ports else path


def _port_key(port: str):
    """Natural order: 1-2.2 before 1-2.10."""
    return [int(n) if n.isdigit() else n for n in re.split(r"(\d+)", port)]


def tower_ports(hid_paths: Iterable, sys_root: str = SYS_HIDRAW) -> List[Tower]:
    """[(port, hid path)] of the towers plugged in, sorted by USB port."""
    found = {}
    for raw in hid_paths:
        path = raw.decode() if isinstance(raw, bytes) else str(raw)
        found[usb_port_of(path, sys_root)] = path
    return sorted(found.items(), key=lambda t: _port_key(t[0]))


def _match(saved: str, towers: Sequence[Tower]) -> Optional[Tower]:
    for port, path in towers:
        if saved in (port, path):
            return port, path
    return None


def choose(station: int, choices: Sequence[str], towers: Sequence[Tower]) -> Optional[Tower]:
    """The tower of `station` (1-based). choices[i] = station i+1's saved
    tower_usb_path ("" = Auto). None = its tower isn't plugged in."""
    saved = choices[station - 1] if station - 1 < len(choices) else ""
    if saved:
        return _match(saved, towers)
    picked = {t for i, c in enumerate(choices) if c and i != station - 1 for t in [_match(c, towers)] if t}
    free = [t for t in towers if t not in picked]
    auto_rank = sum(1 for i in range(station - 1) if i >= len(choices) or not choices[i])
    return free[auto_rank] if auto_rank < len(free) else None


def station_choices(stations: int, read_file: Callable[[int], dict]) -> List[str]:
    """Every station's saved tower_usb_path, read from its settings file."""
    out = []
    for n in range(1, max(1, stations) + 1):
        try:
            out.append(str(read_file(n).get("tower_usb_path") or ""))
        except (OSError, ValueError, AttributeError):
            out.append("")
    return out


def read_station_file(station: int) -> dict:
    from . import paths, settings  # late: tests patch these module attributes
    path = paths.station_settings_file(station) or settings.APP_SETTINGS_FILE
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
