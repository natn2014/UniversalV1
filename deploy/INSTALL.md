# Installing UniversalV1 on a Jetson Orin Nano

Tested on Ubuntu 24.04 (JetPack R39.2, CUDA 13.2), Python 3.12.

## New machine

```bash
git clone git@github.com:natn2014/UniversalV1.git ~/dev/UniversalV1
cd ~/dev/UniversalV1
git checkout imageprocessing
# copy the model(s) that are not in git, e.g. weights/MarkV9_best.pt
./deploy/install.sh
sudo reboot
```

Run it as the user the kiosk runs as, not with `sudo`. It asks for the sudo
password for the system steps, and asks before turning on automatic login,
changing the power mode and setting the fan profile (`--yes` skips the questions).

After the reboot the desktop logs in by itself, and the app starts the last job
and begins inspecting.

## The 12 steps

| # | Step | What it does |
|---|------|--------------|
| 1 | preflight | Jetson, Ubuntu 24.04, CUDA, Python 3.12, 10 GB free, internet, sudo |
| 2 | system | apt: Python build tools, Qt/X11 libraries, zbar, Tesseract (+ headers), HID, fonts with Thai |
| 3 | devices | tower light udev rule; user in `video`, `plugdev`, `dialout`; if the `ufw` firewall is on, opens the face scanner's push port (8088/tcp) |
| 4 | venv | `.venv` with pip / setuptools / wheel |
| 5 | torch | PyTorch with CUDA **first**, then checked on the GPU |
| 6 | opencv | `opencv-python-headless` |
| 7 | ultralytics | YOLO; removes the `opencv-python` it pulls in (its Qt breaks PySide6) and reinstalls headless |
| 8 | pyside6 | Qt user interface |
| 9 | extras | hidapi, pyzbar, pytesseract, tesserocr (fast OCR; optional), pyzk (face scanner SDK; optional) |
| 10 | verify | every import, the GPU, the model file, the test suite |
| 11 | power | nvpmodel 25 W (MAXN SUPER trips over-current on this board); fan profile `cool` in `/etc/nvfancontrol.conf` (the old file is kept as `.before-universalv1`) |
| 12 | autostart | GDM automatic login, no screen lock / blanking, systemd user service |

Versions are pinned in `deploy/constraints-jetson.txt` (frozen from the working
machine). Each step checks its result before the next starts. On a failure, fix
the cause and resume with `./deploy/install.sh --from N`. The log is in
`logs/install.log`.

## Day to day

```bash
./deploy/install.sh --check              # what is installed / missing (no changes)
systemctl --user status universalv1      # is the app running
systemctl --user restart universalv1     # restart the app
journalctl --user -u universalv1 -f      # service messages
tail -f logs/app.log                     # the app's own output
./deploy/install.sh --remove-service     # no more auto start
```

- **Restarts:** the service restarts the app if it crashes, up to 5 times in 2 minutes.
- **Closing on purpose:** closing the window doesn't restart it; it starts again at the next boot / login.
- **One copy at a time:** a second start (for example from VS Code while the service runs) says
  "already running" and exits.

`deploy/wire-harness-detector.service` is from the earlier wire-harness project
(other paths) and is not used.

## Network: one PoE switch (TP-Link TL-SG1008MP)

The line's devices all plug into one switch:

```
              TL-SG1008MP (8-port PoE+ switch)
   ┌──────────┬──────────┬──────────┬──────────┐
 Jetson    Camera 1   Camera 2   Relay board  Face scanner
 .10       .101 (PoE) .102 (PoE) .201         .150
```

**The switch needs no setup.** The TL-SG1008MP is unmanaged: it has no web page, VLANs or
settings. Plug the devices in and it works. What does need setting up is each device's
**IP address** and **power**.

### 1. Fixed IP addresses (required)

There is no DHCP server on this network (unless a router is also plugged in), so give every
device a fixed IP on one subnet, mask `255.255.255.0`:

| Device | IP | Where to set it |
|---|---|---|
| Jetson | `192.168.1.10` | `nmcli` (below) |
| Camera 1 / Camera 2 | `192.168.1.101` / `.102` | The camera's web page (Network > TCP/IP) |
| Relay board | `192.168.1.201` | Its config tool / web page |
| Face scanner | `192.168.1.150` | On the scanner: COMM > Ethernet |

The Jetson (`nmcli con show` lists the connection's exact name):

```bash
nmcli con mod "Wired connection 1" ipv4.method manual ipv4.addresses 192.168.1.10/24
nmcli con up "Wired connection 1"
```

**Avoid two address clashes:**

- **Relay board and face scanner.** ZKTeco scanners usually leave the factory at
  `192.168.1.201`, which is also the relay board's address in the app. Change the scanner to
  `.150` **before** it is on the switch with the relay board.
- **The two cameras.** Dahua cameras all leave the factory with the same address (usually
  `192.168.1.108`). Plug in one camera, change its IP, then plug in the second.

### 2. Power

| Device | Power |
|---|---|
| Dahua cameras | PoE from the switch (about 4–7 W each) |
| Relay board | PoE if it is the PoE version, otherwise its own supply |
| Face scanner | Its 12 V adapter. Check the label: if your unit has no PoE, a PoE splitter with 12 V output also works |
| Jetson Orin Nano | Its own power adapter. The developer kit takes no PoE, but a PoE port is safe: the switch only powers devices that ask for it |

Everything together uses about 20–25 W, well inside the switch's PoE budget.

### 3. Internet (only to install / update)

The line runs without internet. `install.sh` and `git pull` need it: use the Jetson's Wi-Fi,
or plug a router into a spare switch port and add the gateway:

```bash
nmcli con mod "Wired connection 1" ipv4.gateway 192.168.1.1 ipv4.dns 192.168.1.1
nmcli con up "Wired connection 1"
```

### 4. Check

From the Jetson, every device should answer:

```bash
for ip in 101 102 150 201; do ping -c1 -W1 192.168.1.$ip >/dev/null && echo "192.168.1.$ip ok" || echo "192.168.1.$ip NO REPLY"; done
```

Then check in the app:

- Settings > Camera > **Test**, for each station's camera.
- Settings > Relay I/O: the relay board's status is green.
- The Face Scanner card says "connected".

## Two stations with IP (CCTV) cameras

One Jetson can run two inspection stations, each with its own IP camera, job,
result and outputs. Example: the D92 quarter glass Part Check on two tables.

**Network**

- See [Network: one PoE switch](#network-one-poe-switch-tp-link-tl-sg1008mp) above: one
  switch, fixed IPs (cameras `.101` / `.102`), PoE for the cameras.

**Each Dahua camera** (in its own web page, `http://<camera IP>`)

- Main stream: **H.264**, 1920×1080 (or 2560×1440), **10–15 fps**, Smart Codec
  **off**. H.265 and 4K are slower for the Jetson to decode. The sub stream is
  too small to see the sponges.
- Mount the camera so the glass fills most of the picture, with steady lighting.

**The app**

1. Open `app_settings.json` (in the app folder) and set `"stations": 2`, then
   restart the app. A bar at the top now shows **Station 1** and **Station 2**
   with their live results. Tap a station to see its page; both keep running.
2. On each station: **Settings > Camera > Source: IP camera (Dahua / Imou)**.
   Enter the IP, user and password, leave Channel 1 and Main stream, then tap
   **Test**. It should show the picture size, for example `OK: 1920 × 1080`. For
   other brands choose **IP camera (RTSP address)** and type the full address.
   Tap Save.
3. On each station: Job Change > the D92 job. In **Tools**, draw the Part Check
   (AI Seg) area over the whole glass.
4. Outputs: the relay board is shared. On **Station 1 > Settings > Relay I/O**,
   pick roles such as DO1 = Station 1: OK, DO2 = Station 1: NG,
   DO3 = Station 2: OK, DO4 = Station 2: NG. Inputs work the same way
   (Station 2: Trigger).
5. Tower lights (one PATLITE per station, e.g. Left / Right): the app finds each
   tower by its **USB port** (`1-2.1`), not by `/dev/hidrawN`, which changes
   between boots. *Auto (USB order)* gives Station 1 the first port and Station 2
   the next. To pin them, on each station open Settings > Tower & Buzzer, pick the
   USB port, press **Identify** (the tower flashes yellow and beeps for 3 s) and
   Save. A station never falls back to another station's tower. Keep each tower in
   its port. Station names: `"station_name"` in each settings file (e.g. "Left").
6. Boot: each station reopens its last job and starts inspecting (Settings >
   Camera > *Start inspecting when the app opens*). `./deploy/install.sh --check`
   lists the stations, their boot jobs and towers.

Station 2 keeps its own settings in `app_settings_s2.json` and its own last job.
Jobs are shared by both stations. NG images from station 2 are tagged `S2` in
the Log.

**Model speed:** build a TensorRT engine on the Jetson once (close the app
first; it takes 5–15 min):

```bash
.venv/bin/python tools/export_trt.py weights/d92_quarter_glass_det1280_ce.pt
```

This writes `weights/d92_quarter_glass_det1280_ce.engine`, which the app then uses
instead of the `.pt`. Build it again after each retrain.

The **D92_QUARTER_GLASS** job uses `d92_quarter_glass_det1280_ce.pt`, a box
(detection) model: the fastest one. The box around the angled glass covers more
than the glass, so on each station draw the Part Check area tightly with the
**sponge parts bin outside it**, and check that a loose sponge next to the glass
is not counted. If it is, set the tool's model to the segmentation model
`weights/d92_quarter_glass_seg1600_ce.pt` (slower).

## Face scanner NG reset (ZKTeco SpeedFace-V3L)

When this is on, an NG stays on the Monitor (and on the NG relay output) until an allowed
person shows their face at the scanner. Each reset is written to `ng_logs/ng_resets.csv`
(time, station, job, user ID, name). One scanner serves both stations: a scan resets the
station on screen, or the only station that has an NG.

1. **Network:** plug the scanner into the same PoE switch (the V3L needs a 12 V adapter unless
   you use a PoE splitter). Give it a fixed IP on the same subnet, e.g. 192.168.1.150 (it usually
   leaves the factory at .201, the relay board's address: see the Network section)
   (scanner menu **COMM > Ethernet**).
2. **Enrol** the supervisors' faces on the scanner (**User Mgt > New User**). Note their user IDs.
3. **Connection.** Use one of these:
   - **ADMS push (recommended, nothing to install):** on the scanner, **COMM > Cloud Server
     Setting**: server address = the Jetson's IP, port = `8088`, HTTPS / domain name off. The
     scanner also takes its clock from the Jetson. `install.sh` step 3 opens the port when the
     firewall is on. If you changed the port later, run `./deploy/install.sh --from 3` again.
   - **TCP/IP SDK:** `install.sh` step 9 installs pyzk (or `./deploy/install.sh --from 9`), then choose "TCP/IP SDK" in the app with the
     scanner's IP, port 4370 and its comm key (**COMM > Comm Key**, 0 = none).
4. **In the app:** on Station 1, **Settings > Relay I/O > Face Scanner (NG reset)**:
   - tick **Reset NG with the face scanner**;
   - pick the connection;
   - type the **Allowed IDs**, e.g. `1, 5` (empty = anyone enrolled);
   - Save.

   The status line turns green ("connected") once the scanner checks in, about 30 s after its
   Cloud Server setting is saved.
5. **Test:** make an NG, then scan an allowed face. The Monitor goes back to STANDBY and the
   status bar shows "NG reset by <name> (ID n)". A face that isn't allowed shows "... is not
   allowed to reset NG".

If the scanner is down, nobody can clear an NG. As a fallback, tick **Confirm NG button on
screen works too**, or untick the face scanner.
