import json

from PySide6.QtCore import QObject, Signal

from .optional_deps import BUZZER_ON
from .paths import APP_SETTINGS_FILE

# Buzzer defaults to on so NG buzzes out of the box — the app auto-starts on
# boot, so an unpersisted default-off would silently disable the alarm.
DEFAULT_APP_SETTINGS = {
    "buzzer_enabled": True,
    "buzzer_pattern": BUZZER_ON,
    "ok_beep_enabled": True,
    "ok_beep_ms": 50,
    # Minimum time a STANDBY/OK/NG judgement is held before it may change.
    "state_hold_ms": 1000,
    # Required Marks: a mark found OK stays OK this long (a frame or two lost
    # doesn't flip it), and is NG only after this long without it. 0 = off.
    "mark_hold_ms": 1000,
    # When the app opens with the last job loaded, start inspecting at once.
    "auto_start": True,
    # Camera capture size "WxH"; falls back to 640x480 if the camera can't.
    "camera_resolution": "1920x1080",
    # Training options (Train tab): augmentation preset, flips, epochs.
    # Mirror defaults off: it breaks printed text and left/right parts.
    "train_augment": "light",
    "train_mirror": False,
    "train_flip_ud": False,
    # Turn samples by up to ±180° (orientation / pose models).
    "train_rotate_any": False,
    "train_epochs": 50,
    # OK/NG cycle counters, persisted so a kiosk restart doesn't lose them.
    "ok_count": 0,
    "ng_count": 0,
    # Auto capture: stop at this many images per part, save when the frame
    # is within this many bits (of 64) of a master, at most once per interval.
    "autocapture_max_images": 200,
    "autocapture_threshold": 10,
    "autocapture_interval_ms": 1000,
    # After a save, wait until no master matches (part removed) before the
    # next one, so one part held in view is saved once, not every interval.
    "autocapture_wait_clear": True,
    # NG image log (ng_logs/): the oldest images are deleted to keep it under
    # this size. 0 = no limit.
    "ng_log_max_gb": 5.0,
    # OCR / code tools run at most this often, in their own thread, so the
    # live view stays smooth.
    "slow_tool_hz": 2.0,
    # The rate used instead when Part Check is the only slow tool of the job:
    # it is a fast model, and 2 Hz makes detection look sluggish.
    "part_check_hz": 10.0,
    # Camera image adjustments (app/image_adjust.py): how the camera is
    # mounted (mirror / flip) and colour enhancement, before anything sees it.
    "camera_mirror": False,
    "camera_flip": False,
    "camera_brightness": 0,
    "camera_contrast": 100,
    "camera_saturation": 100,
    "camera_gamma": 1.0,
    "camera_clahe": False,
    # Relay I/O board (app/relay_io.py, Waveshare Modbus POE ETH Relay 8DI/8DO).
    # Roles per channel "1".."8": DI none / trigger / confirm_ng, DO none / ok / ng.
    "relay_enabled": False,
    "relay_host": "192.168.1.201",
    "relay_port": 4196,
    "relay_address": 1,
    "relay_protocol": "rtu_tcp",
    "relay_di_roles": {},
    "relay_do_roles": {},
    "relay_do_pulse_ms": 0,  # 0 = OK / NG outputs stay on while the result lasts
    "language": "en",
    # Stations (one camera + one result each). Read from app_settings.json
    # (station 1) only; 2 adds a Station 2 page with app_settings_s2.json.
    "stations": 1,
    "station_name": "",  # shown in the station bar; "" = "Station <n>"
    # Camera source: "" = the USB camera picked in Settings, or a network
    # stream URL (rtsp://user:pass@ip:554/...) for an IP / CCTV camera.
    "camera_source": "",
    "camera_rtsp_transport": "tcp",  # "tcp" (reliable) or "udp"
    # How Settings builds camera_source: "usb", "dahua" (fields below) or "url".
    "camera_source_kind": "usb",
    "camera_ip": "",
    "camera_user": "admin",
    "camera_password": "",
    "camera_channel": 1,
    "camera_subtype": 0,  # Dahua: 0 = main stream (full size), 1 = sub stream
    # PATLITE tower USB path (hidapi); "" = the first tower found.
    "tower_usb_path": "",
    # ZKTeco face scanner (app/face_scanner.py, e.g. SpeedFace-V3L): an NG
    # stays until an allowed person shows their face. Station 1's file only.
    "face_enabled": False,
    "face_protocol": "push",  # "push" (ADMS: the scanner sends to us) or "sdk" (pyzk, TCP 4370)
    "face_push_port": 8088,  # push: the port set on the scanner (Cloud Server Setting)
    "face_ip": "",  # sdk: the scanner's IP
    "face_port": 4370,
    "face_comm_key": 0,
    "face_users": "",  # user IDs allowed to reset, e.g. "1, 5"; "" = anyone enrolled
    "face_max_age_s": 120,  # older scans (records the scanner buffered) don't count
    "face_allow_button": False,  # True: Confirm NG on screen still works too  # UI language: "en" / "th" (flags in the tab bar corner)
}


def load_app_settings(path=None) -> dict:
    settings = dict(DEFAULT_APP_SETTINGS)
    try:
        data = json.loads((path or APP_SETTINGS_FILE).read_text())
        for key, default in DEFAULT_APP_SETTINGS.items():
            if key in data:
                settings[key] = type(default)(data[key])
    except (OSError, ValueError, TypeError):
        pass
    return settings


def save_app_settings(settings: dict, path=None) -> None:
    path = path or APP_SETTINGS_FILE
    data = {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        pass
    data.update(settings)
    path.write_text(json.dumps(data, indent=2))


# Written to disk at once: counters and operator toggles outside Settings.
# Every other key is a Settings value: live in memory at once, on disk only
# after commit() (the Settings tab's Save), back to the saved value on revert().
IMMEDIATE_KEYS = {"ok_count", "ng_count", "buzzer_enabled", "language",
                  # Training Options are saved by their own dialog, not the Settings tab.
                  "train_augment", "train_mirror", "train_flip_ud", "train_rotate_any",
                  "train_epochs"}


# One value for every station: they share one GPU, so the AI check rates are
# set once (StationsWindow copies a change, and its Save, to every station).
SHARED_KEYS = ("part_check_hz", "slow_tool_hz")


class AppSettings(QObject):
    """In-memory copy of app_settings.json, shared by every tab."""

    changed = Signal(list)  # keys whose value changed (set or revert)
    committed = Signal()  # Save: the values are written to the file

    def __init__(self, path=None) -> None:
        """path: this station's settings file (None = app_settings.json)."""
        super().__init__()
        self._path = path
        self._values = load_app_settings(path)
        self._saved = dict(self._values)

    def __getitem__(self, key: str):
        return self._values[key]

    def set(self, **values) -> None:
        keys = [k for k, v in values.items() if self._values.get(k) != v]
        self._values.update(values)
        immediate = {k: v for k, v in values.items() if k in IMMEDIATE_KEYS}
        if immediate:
            self._saved.update(immediate)
            save_app_settings(immediate, self._path)
        if keys:
            self.changed.emit(keys)

    def unsaved_keys(self) -> list:
        return sorted(k for k, v in self._values.items() if self._saved.get(k) != v)

    def commit(self) -> None:
        if self.unsaved_keys():
            self._saved = dict(self._values)
            save_app_settings(self._saved, self._path)
            self.committed.emit()

    def commit_keys(self, keys) -> None:
        """Saves only these keys (a shared value saved on another station);
        this station's other unsaved edits stay unsaved."""
        part = {k: self._values[k] for k in keys if self._saved.get(k) != self._values[k]}
        if part:
            self._saved.update(part)
            save_app_settings(part, self._path)

    def revert(self) -> list:
        """Back to the saved values; returns the keys that changed."""
        keys = self.unsaved_keys()
        self._values.update({k: self._saved[k] for k in keys})
        if keys:
            self.changed.emit(keys)
        return keys
