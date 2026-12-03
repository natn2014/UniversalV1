"""Small ONVIF client for the line's IP cameras (Imou / Dahua IPC-F22), which
have no web page: read their info, set the main stream's frame rate, set a
fixed IP. Standard library only.

    python3 tools/onvif_camera.py IP info
    python3 tools/onvif_camera.py IP video                  # main stream settings
    python3 tools/onvif_camera.py IP fps 15                  # set main stream fps (GOV = 2 s)
    python3 tools/onvif_camera.py IP set-ip 192.168.1.109    # fixed IP, /24, DHCP off

Login: --user admin (default) and the password from --password or the
CAMERA_PASSWORD environment variable. The camera must have been given a
password first (Imou Life app / Dahua ConfigTool); before that, logins fail.
Dahua / Imou lock the account after about 5 wrong passwords: try once, not in
a loop. Requests are signed with the camera's own clock (WS-UsernameToken
digest), so a camera whose clock still reads 2000-01-01 works.
"""

import argparse
import base64
import hashlib
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

NS = ('xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:tds="http://www.onvif.org/ver10/device/wsdl" '
      'xmlns:trt="http://www.onvif.org/ver10/media/wsdl" xmlns:tt="http://www.onvif.org/ver10/schema"')
MAIN_STREAM = "VideoEncoder000"


def post(url: str, body: str, header: str = "", timeout: float = 15.0):
    xml = (f'<?xml version="1.0" encoding="UTF-8"?><s:Envelope {NS}><s:Header>{header}</s:Header>'
           f'<s:Body>{body}</s:Body></s:Envelope>')
    req = urllib.request.Request(url, xml.encode(), {"Content-Type": "application/soap+xml; charset=utf-8"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf8", "replace")


def camera_time(ip: str) -> datetime:
    _, t = post(f"http://{ip}/onvif/device_service", "<tds:GetSystemDateAndTime/>")
    utc = re.search(r"<tt:UTCDateTime>(.*?)</tt:UTCDateTime>", t, re.S)
    if not utc:
        raise SystemExit(f"{ip}: no ONVIF answer")
    v = lambda tag: int(re.search(rf"<tt:{tag}>(\d+)</tt:{tag}>", utc.group(1)).group(1))
    return datetime(v("Year"), v("Month"), v("Day"), v("Hour"), v("Minute"), v("Second"), tzinfo=timezone.utc)


def security(ip: str, user: str, password: str) -> str:
    nonce = os.urandom(16)
    created = (camera_time(ip) + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    digest = base64.b64encode(hashlib.sha1(nonce + created.encode() + password.encode()).digest()).decode()
    return ('<Security s:mustUnderstand="1" xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd">'
            f'<UsernameToken><Username>{user}</Username><Password Type="http://docs.oasis-open.org/wss/2004/01/'
            f'oasis-200401-wss-username-token-profile-1.0#PasswordDigest">{digest}</Password>'
            '<Nonce EncodingType="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary">'
            f'{base64.b64encode(nonce).decode()}</Nonce><Created xmlns="http://docs.oasis-open.org/wss/2004/01/'
            f'oasis-200401-wss-wssecurity-utility-1.0.xsd">{created}</Created></UsernameToken></Security>')


class Camera:
    def __init__(self, ip: str, user: str, password: str) -> None:
        self.ip, self.user, self.password = ip, user, password

    def call(self, service: str, body: str):
        code, text = post(f"http://{self.ip}/onvif/{service}", body, security(self.ip, self.user, self.password))
        fault = re.search(r"<s:Text[^>]*>([^<]*)</s:Text>", text)
        if code != 200:
            raise SystemExit(f"{self.ip}: HTTP {code} {fault.group(1) if fault else text[:200]}")
        return text

    def info(self) -> dict:
        t = self.call("device_service", "<tds:GetDeviceInformation/>")
        return {k: (re.search(rf"<tds:{k}>([^<]*)", t) or [None, ""])[1]
                for k in ("Manufacturer", "Model", "FirmwareVersion", "SerialNumber")}

    def _encoder(self) -> str:
        t = self.call("media_service", f"<trt:GetVideoEncoderConfiguration><trt:ConfigurationToken>{MAIN_STREAM}"
                                       "</trt:ConfigurationToken></trt:GetVideoEncoderConfiguration>")
        m = re.search(rf'<trt:Configuration token="{MAIN_STREAM}">(.*?)</trt:Configuration>', t, re.S)
        if not m:
            raise SystemExit(f"{self.ip}: no {MAIN_STREAM} in the answer")
        return m.group(1)

    def video(self) -> dict:
        cfg = self._encoder()
        g = lambda tag: (re.search(rf"<tt:{tag}>([^<]*)</tt:{tag}>", cfg) or [None, ""])[1]
        return {"encoding": g("Encoding"), "size": f"{g('Width')}x{g('Height')}", "fps": g("FrameRateLimit"),
                "kbps": g("BitrateLimit"), "gov": g("GovLength")}

    def set_fps(self, fps: int) -> None:
        cfg = self._encoder()
        cfg = re.sub(r"<tt:FrameRateLimit>\d+</tt:FrameRateLimit>", f"<tt:FrameRateLimit>{fps}</tt:FrameRateLimit>", cfg)
        cfg = re.sub(r"<tt:GovLength>\d+</tt:GovLength>", f"<tt:GovLength>{fps * 2}</tt:GovLength>", cfg)
        self.call("media_service", f'<trt:SetVideoEncoderConfiguration><trt:Configuration token="{MAIN_STREAM}">'
                                   f"{cfg}</trt:Configuration><trt:ForcePersistence>true</trt:ForcePersistence>"
                                   "</trt:SetVideoEncoderConfiguration>")

    def set_ip(self, address: str, prefix: int = 24) -> None:
        self.call("device_service",
                  "<tds:SetNetworkInterfaces><tds:InterfaceToken>eth0</tds:InterfaceToken><tds:NetworkInterface>"
                  "<tt:Enabled>true</tt:Enabled><tt:IPv4><tt:Enabled>true</tt:Enabled><tt:Manual>"
                  f"<tt:Address>{address}</tt:Address><tt:PrefixLength>{prefix}</tt:PrefixLength></tt:Manual>"
                  "<tt:DHCP>false</tt:DHCP></tt:IPv4></tds:NetworkInterface></tds:SetNetworkInterfaces>")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ip")
    ap.add_argument("action", choices=["info", "video", "fps", "set-ip"])
    ap.add_argument("value", nargs="?")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default=os.environ.get("CAMERA_PASSWORD", ""))
    args = ap.parse_args(argv)
    if not args.password:
        raise SystemExit("give --password or set CAMERA_PASSWORD")
    cam = Camera(args.ip, args.user, args.password)
    if args.action == "info":
        print(args.ip, cam.info())
    elif args.action == "video":
        print(args.ip, cam.video())
    elif args.action == "fps":
        cam.set_fps(int(args.value))
        print(args.ip, "now", cam.video())
    elif args.action == "set-ip":
        cam.set_ip(args.value)
        print(f"{args.ip}: set to {args.value}/24 (DHCP off); it answers there from now on")
    return 0


if __name__ == "__main__":
    sys.exit(main())
