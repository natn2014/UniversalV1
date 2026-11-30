"""Settings > Camera: where this station's picture comes from (a USB camera
or an IP / CCTV camera over the LAN), and which PATLITE tower is its own.

The chosen network address is saved as `camera_source` in the station's
settings; the Monitor's Start opens it (app/camera.py, VideoWorker).
"""

import threading

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ...camera import dahua_rtsp_url, is_network_source, mask_url, open_network_capture
from ...context import AppContext
from ...i18n import tr
from ...widgets.layout import row, tip_label
from ...widgets.touch_input import attach_keyboard, attach_numpad

KINDS = (("usb", "USB camera"), ("dahua", "IP camera (Dahua / Imou)"), ("url", "IP camera (RTSP address)"))
STREAMS = ((0, "Main stream (full size)"), (1, "Sub stream (small)"))


def source_url(settings) -> str:
    """camera_source for the chosen kind and fields ("" = USB)."""
    kind = settings["camera_source_kind"]
    if kind == "dahua" and settings["camera_ip"].strip():
        return dahua_rtsp_url(settings["camera_ip"], settings["camera_user"], settings["camera_password"],
                              settings["camera_channel"], settings["camera_subtype"])
    if kind == "url" and is_network_source(settings["camera_source"]):
        return settings["camera_source"].strip()
    return ""


def test_stream(url: str, transport: str = "tcp") -> str:
    """Grabs one frame: "OK: 1920 × 1080" or why it failed (blocking)."""
    cap = open_network_capture(url, transport)
    if cap is None:
        return "Can't connect: check the IP, user / password and that the camera is on the LAN."
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        return "Connected but no picture: check the channel / stream."
    return f"OK: {frame.shape[1]} × {frame.shape[0]}"


class _Tester(QObject):
    done = Signal(str)


def make_camera_source_section(ctx: AppContext, usb_row_widgets: list):
    """The source picker and its fields, for the Camera card. usb_row_widgets
    (the USB camera combo / Scan button) show only for "USB camera".
    Returns (widget, reload)."""
    settings = ctx.settings
    box = QWidget()
    box.setObjectName("clearBox")
    layout = QVBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)

    kind = QComboBox()
    for value, text in KINDS:
        kind.addItem(text, value)
    layout.addLayout(row(tip_label("Source:", "USB camera plugged into this computer, or an IP / CCTV camera on the "
                                              "LAN (RTSP).", kind), kind, None))

    ip = QLineEdit()
    ip.setPlaceholderText("192.168.1.101")
    attach_keyboard(ip, "Camera IP Address", allowed_chars="0123456789.")
    user = QLineEdit()
    attach_keyboard(user, "Camera User")
    password = QLineEdit()
    password.setEchoMode(QLineEdit.Password)
    attach_keyboard(password, "Camera Password")
    channel = QSpinBox()
    channel.setRange(1, 64)
    attach_numpad(channel, "Camera Channel")
    stream = QComboBox()
    for value, text in STREAMS:
        stream.addItem(text, value)
    url = QLineEdit()
    url.setPlaceholderText("rtsp://user:password@192.168.1.101:554/...")
    attach_keyboard(url, "RTSP Address")
    test = QPushButton("Test")
    result = QLabel()
    result.setObjectName("hint")
    result.setWordWrap(True)
    result.setProperty("_i18n_skip", True)
    result.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    dahua_rows = [row(tip_label("IP address:", "The camera's fixed IP on the LAN (set in its web page).", ip), ip),
                  row(QLabel("User:"), user),
                  row(QLabel("Password:"), password),
                  row(tip_label("Channel:", "1 for a camera; the NVR input for a recorder.", channel), channel, None),
                  row(tip_label("Stream:", "Main stream: full size, needed to see small parts.", stream), stream)]
    url_row = row(tip_label("Address:", "Full RTSP address of any ONVIF / RTSP camera.", url), url)
    holders = []
    for lay in dahua_rows + [url_row, row(test, result)]:
        w = QWidget()
        w.setObjectName("clearBox")
        lay.setContentsMargins(0, 0, 0, 0)
        w.setLayout(lay)
        layout.addWidget(w)
        holders.append(w)
    dahua_w, url_w, test_w = holders[:5], holders[5], holders[6]

    def show_kind() -> None:
        k = kind.currentData()
        for w in dahua_w:
            w.setVisible(k == "dahua")
        url_w.setVisible(k == "url")
        test_w.setVisible(k != "usb")
        for w in usb_row_widgets:
            w.setVisible(k == "usb")

    def save() -> None:
        values = dict(camera_source_kind=kind.currentData(), camera_ip=ip.text().strip(),
                      camera_user=user.text().strip(), camera_password=password.text(),
                      camera_channel=channel.value(), camera_subtype=stream.currentData())
        if kind.currentData() == "url":
            values["camera_source"] = url.text().strip()
        settings.set(**values)
        if kind.currentData() != "url":
            settings.set(camera_source=source_url(settings))
        show_kind()

    tester = _Tester(box)
    tester.done.connect(lambda text: (result.setText(tr(text) if not text.startswith("OK") else text),
                                      test.setEnabled(True)))

    def run_test() -> None:
        address = source_url(settings)
        if not address:
            result.setText(tr("Enter the camera's IP address (or RTSP address) first."))
            return
        test.setEnabled(False)
        result.setText(tr("Connecting to {}...").format(mask_url(address)))
        transport = settings["camera_rtsp_transport"]
        threading.Thread(target=lambda: tester.done.emit(test_stream(address, transport)), daemon=True).start()

    test.clicked.connect(run_test)

    def reload() -> None:
        widgets = (kind, ip, user, password, channel, stream, url)
        for w in widgets:
            w.blockSignals(True)
        kind.setCurrentIndex(max(0, kind.findData(settings["camera_source_kind"])))
        ip.setText(settings["camera_ip"])
        user.setText(settings["camera_user"])
        password.setText(settings["camera_password"])
        channel.setValue(int(settings["camera_channel"]))
        stream.setCurrentIndex(max(0, stream.findData(int(settings["camera_subtype"]))))
        url.setText(settings["camera_source"] if settings["camera_source_kind"] == "url" else "")
        for w in widgets:
            w.blockSignals(False)
        show_kind()

    reload()
    kind.currentIndexChanged.connect(lambda _: save())
    stream.currentIndexChanged.connect(lambda _: save())
    channel.valueChanged.connect(lambda _: save())
    for edit in (ip, user, password, url):
        edit.editingFinished.connect(save)
        edit.textChanged.connect(lambda _=None: save())
    return box, reload


def make_tower_picker(ctx: AppContext):
    """Which PATLITE tower is this station's (Left / Right ...), by USB port.
    Returns (row layout, reload)."""
    from ...tower import hid_tower_paths
    from ...tower_ports import read_station_file, station_choices, tower_ports

    combo = QComboBox()
    scan = QPushButton(tr("Scan"))
    identify = QPushButton(tr("Identify"))
    identify.setToolTip(tr("Flash this station's tower yellow with a beep for 3 s."))

    def owners() -> dict:
        """USB port / path -> the other station that picked it by hand."""
        stations = max(int(read_station_file(1).get("stations", 1) or 1), ctx.station)
        return {c: n for n, c in enumerate(station_choices(stations, read_station_file), 1)
                if c and n != ctx.station}

    def fill() -> None:
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(tr("Auto (USB order)"), "")
        taken = owners()
        for port, path in tower_ports(hid_tower_paths()):
            text = tr("USB port {}").format(port)
            other = taken.get(port) or taken.get(path)
            if other:
                text += "  " + tr("(used by Station {})").format(other)
            combo.addItem(text, port)
        wanted = ctx.settings["tower_usb_path"]
        if wanted and combo.findData(wanted) < 0:
            combo.addItem(tr("Not plugged in (USB {})").format(wanted), wanted)
        combo.setCurrentIndex(max(0, combo.findData(wanted)))
        combo.blockSignals(False)

    def chosen() -> None:
        ctx.settings.set(tower_usb_path=combo.currentData() or "")
        ctx.tower.shutdown()
        ctx.tower.connect_device()

    combo.currentIndexChanged.connect(lambda _: chosen())
    scan.clicked.connect(fill)
    identify.clicked.connect(lambda: ctx.tower.identify())
    fill()
    layout = row(tip_label("Tower:", "With one tower per station (Left / Right), pick this station's USB port, "
                                     "then press Identify: that tower flashes. Auto = station 1 takes the first "
                                     "USB port, station 2 the next.", combo), combo, scan, identify)
    return layout, fill
