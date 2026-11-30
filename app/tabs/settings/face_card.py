"""Settings > Relay I/O > Face Scanner: the ZKTeco terminal that resets an NG."""

import socket

from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel, QLineEdit, QPushButton, QSizePolicy, QSpinBox, QWidget

from ...context import AppContext
from ...face_scanner import PROTOCOLS
from ...i18n import tr, translator
from ...theme import make_icon
from ...widgets.layout import make_card, row, tip_label
from ...widgets.touch_input import attach_keyboard, attach_numpad
from .relay_card import _ip_error


def local_ips() -> list:
    """This PC's IPv4 addresses on the LAN (what to type into the scanner)."""
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:  # the address the default route uses (no packet is sent)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.168.1.1", 9))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def make_face_card(ctx: AppContext):
    """Returns (card, reload)."""
    card, body = make_card("Face Scanner (NG reset)", icon="relay")
    if not ctx.owns_face:
        note = QLabel(tr("The face scanner is shared by all stations. Set it up on Station 1."))
        note.setWordWrap(True)
        body.addWidget(note)
        return card, lambda: None
    settings, face = ctx.settings, ctx.face
    hint = QLabel("An NG stays on until an allowed person shows their face at the ZKTeco scanner "
                  "(e.g. SpeedFace-V3L). The scan resets the station on screen, or the only one with an NG. "
                  "Each reset is written to ng_logs/ng_resets.csv.")
    hint.setObjectName("hint")
    hint.setWordWrap(True)
    enabled = QCheckBox("Reset NG with the face scanner")
    protocol = QComboBox()
    for value, text in PROTOCOLS:
        protocol.addItem(text, value)
    push_port = QSpinBox()
    push_port.setRange(1, 65535)
    attach_numpad(push_port, "Face Scanner Push Port")
    push_note = QLabel()
    push_note.setObjectName("hint")
    push_note.setWordWrap(True)
    push_note.setProperty("_i18n_skip", True)
    ip = QLineEdit()
    ip.setPlaceholderText("192.168.1.150")
    attach_keyboard(ip, "Face Scanner IP Address", allowed_chars="0123456789.", validate=_ip_error)
    port = QSpinBox()
    port.setRange(1, 65535)
    attach_numpad(port, "Face Scanner Port")
    key = QSpinBox()
    key.setRange(0, 999999)
    attach_numpad(key, "Face Scanner Comm Key")
    users = QLineEdit()
    users.setPlaceholderText("1, 5, 12")
    attach_keyboard(users, "User IDs Allowed to Reset NG", allowed_chars="0123456789, ")
    allow_button = QCheckBox("Confirm NG button on screen works too")
    status = QLabel()
    status.setWordWrap(True)
    status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    last = QLabel()
    last.setWordWrap(True)
    last.setObjectName("hint")
    last.setProperty("_i18n_skip", True)
    reconnect = QPushButton("Connect")
    reconnect.setIcon(make_icon("refresh", "#e0e0e0"))

    body.addWidget(hint)
    body.addWidget(enabled)
    body.addWidget(tip_label("Connection:", "ADMS push: set on the scanner, COMM > Cloud Server Setting "
                             "(server = this PC's IP, the port below, HTTPS off). SDK: the app connects to the "
                             "scanner's IP on port 4370 (needs pyzk).", protocol))
    body.addWidget(protocol)
    push_rows = [row(tip_label("Push port:", "The port typed into the scanner's Cloud Server Setting.", push_port),
                     None, push_port)]
    sdk_rows = [row(tip_label("Scanner IP:", "COMM > Ethernet on the scanner.", ip), ip),
                row(tip_label("Port:", "4370 unless changed on the scanner.", port), None, port),
                row(tip_label("Comm key:", "COMM > Comm Key on the scanner, 0 = none.", key), None, key)]
    for layout in push_rows + sdk_rows:
        body.addLayout(layout)
    body.addWidget(push_note)
    body.addLayout(row(tip_label("Allowed IDs:", "User IDs (as enrolled on the scanner) who may reset an NG. "
                                 "Empty = anyone the scanner recognises.", users), users))
    body.addWidget(allow_button)
    status_row = row(reconnect)
    status_row.insertWidget(0, status, 1)
    body.addLayout(status_row)
    body.addWidget(last)

    def show_kind() -> None:
        push = protocol.currentData() == "push"
        for layout in push_rows:
            _show_layout(layout, push)
        for layout in sdk_rows:
            _show_layout(layout, not push)
        push_note.setVisible(push)
        ips = ", ".join(local_ips()) or "?"
        push_note.setText(tr("On the scanner: COMM > Cloud Server Setting > Server address {}, port {}.").format(
            ips, push_port.value()))

    def ip_done() -> None:
        text = ip.text().strip()
        if text and _ip_error(text):
            ip.setStyleSheet("border: 2px solid #c0392b;")
            return
        ip.setStyleSheet("")
        settings.set(face_ip=text)

    enabled.toggled.connect(lambda on: settings.set(face_enabled=on))
    protocol.currentIndexChanged.connect(lambda _: (settings.set(face_protocol=protocol.currentData()), show_kind()))
    push_port.valueChanged.connect(lambda v: (settings.set(face_push_port=v), show_kind()))
    ip.editingFinished.connect(ip_done)
    port.valueChanged.connect(lambda v: settings.set(face_port=v))
    key.valueChanged.connect(lambda v: settings.set(face_comm_key=v))
    users.editingFinished.connect(lambda: settings.set(face_users=users.text().strip()))
    allow_button.toggled.connect(lambda on: settings.set(face_allow_button=on))
    reconnect.clicked.connect(lambda: (ip_done(), face.restart()))

    def show_status(connected: bool, text: str) -> None:
        status.setText(tr(text))
        status.setStyleSheet(f"color: {'#7ee08a' if connected else '#ffcf73'}; font-weight: 700;")

    face.connection_changed.connect(show_status)
    face.message.connect(lambda text: last.setText(tr(text)))
    face.scanned.connect(lambda scan: last.setText(tr("Last reset: {}").format(scan.who)))
    translator().language_changed.connect(lambda _: (show_status(face.connected, face.text), show_kind()))
    show_status(face.connected, face.text)

    def reload() -> None:
        for w in (enabled, protocol, push_port, ip, port, key, users, allow_button):
            w.blockSignals(True)
        enabled.setChecked(settings["face_enabled"])
        protocol.setCurrentIndex(max(protocol.findData(settings["face_protocol"]), 0))
        push_port.setValue(settings["face_push_port"])
        ip.setText(settings["face_ip"])
        port.setValue(settings["face_port"])
        key.setValue(settings["face_comm_key"])
        users.setText(settings["face_users"])
        allow_button.setChecked(settings["face_allow_button"])
        for w in (enabled, protocol, push_port, ip, port, key, users, allow_button):
            w.blockSignals(False)
        show_kind()

    reload()
    card.enabled_check, card.protocol_combo, card.push_port_spin, card.ip_edit = enabled, protocol, push_port, ip
    card.users_edit, card.allow_button_check, card.status_label, card.last_label = users, allow_button, status, last
    return card, reload


def _show_layout(layout, visible: bool) -> None:
    for i in range(layout.count()):
        widget = layout.itemAt(i).widget()
        if isinstance(widget, QWidget):
            widget.setVisible(visible)
