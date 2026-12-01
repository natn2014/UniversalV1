# UniversalV1 — Wire Harness Vision Inspection

**English** · [ภาษาไทย](#ภาษาไทย)

A Keyence-style inspection station for wire harnesses. A USB camera and a YOLO model decide **OK / NG / STANDBY**, and a PATLITE tower light and buzzer signal the result. It runs as a full-screen touch kiosk on an NVIDIA Jetson Orin Nano.

![Monitor screen](docs/images/monitor_running.png)

📘 **User manual:** [English](docs/USER_MANUAL_EN.md) · [ภาษาไทย](docs/USER_MANUAL_TH.md)

## See it in action

Recorded on the real station, with the live camera and a real harness.

| 1. Switch job by barcode | 2. Review NG pictures |
|---|---|
| ![Barcode scan demo](docs/gifs/barcode.gif) | ![NG log demo](docs/gifs/log.gif) |
| **Job Change → Scan Barcode...**: hold the label on the red line. The part number is read, and the job is loaded or created. | **Log** tab: tap a thumbnail, pinch with two fingers to zoom on the detections, double-tap to fit. |
| **3. Adjust detection settings** | **4. Correct labels for training** |
| ![Settings demo](docs/gifs/settings.gif) | ![Train demo](docs/gifs/train.gif) |
| **Settings** tab: confidence, max detections and state hold time take effect immediately on the live view. | **Train** tab: pick an image, tap a box, choose the right class, **Confirm**. |

## Image-processing tools (Keyence IV4 / CV-X style)

Next to YOLO, each job can hold rule-based **vision tools**. They work like the tools of a Keyence IV4 / CV-X vision sensor: each one checks one thing in its own area of the image, and together they decide OK / NG (gate **AND** or **OR**, together with YOLO). They are set up in the **Tools** tab.

| 1. Tool Catalog | 2. Eyedropper (Pick Color / Pick Gray) |
|---|---|
| ![Tool Catalog demo](docs/gifs/tool_catalog.gif) | ![Eyedropper demo](docs/gifs/eyedropper.gif) |
| **Add Tool** opens the catalog. Tap a category, then a tool: the **Application Navigator** on the right explains it with an example. **Add** (or a double tap) confirms, then you drag the tool's area on the image. | Tap the color (or gray level) to count on the image, and tap more spots to add them. **− Narrower / + Wider** adjust it in steps. What is counted is shown live in yellow. |
| **3. Pattern Search** | **4. What each tool counts** |
| ![Pattern Search demo](docs/gifs/pattern_search.gif) | ![Counted pixels demo](docs/gifs/counted_pixels.gif) |
| Teach one mark (drag a box around it). Every copy is then found at any angle and counted, with its score and angle. | Area, Edge Pixels, Blob Count and Color Prohibit show exactly the pixels they count: see-through yellow, or red for a forbidden color. |

| Category | Tools |
|---|---|
| Position | **Position Adjust**: finds the part, and the other tools follow it when it moves or turns. **Orientation (AI)**: a pose model trained in the Train tab finds the part's head and tail and judges which way it faces (0-360°), so a reversed part is NG. |
| Color | **Color Area** (% of the taught color), **Color Average** (ΔE to the master), **Color Prohibit** (NG on a forbidden color) |
| Brightness | **Area (mono)**, **Brightness Average**, **Edge Pixels**, **Shading Uniformity** |
| Measure | **Width**, **Edge Presence**, **Pitch**, **Diameter** (px, or mm after **Calibrate mm**) |
| Text & Code | **OCR Text** (Tesseract), **Code QR / 1D** (zbar). They run at 2 Hz in their own thread, so the live view stays at full frame rate. |
| Pattern & Count | **Outline**, **Pattern Search** (ShapeTrax-style, any angle), **Blob Count** |

How to set up a tool:
1. **Tools** tab. The camera starts live; **Snapshot** freezes a frame and **Resume Live** goes back.
2. **Add Tool** → pick it in the catalog → drag its area on the image. Pattern Search then asks for a box around one copy of the pattern.
3. **Teach** (from the frozen frame), or **Pick Color / Pick Gray** for the color and brightness tools.
4. Set the OK range under **Limits**. **Set from current ±10 %** is a quick start. Tools are saved with the job and judged live on the Monitor tab.

The tool design and the per-tool details are in [core_function.md](core_function.md); the development log is in [develop_record.md](develop_record.md). The GIFs above are drawn scenes recorded offscreen by `tools/make_readme_gifs.py`.

## Gauge Reader

A job can judge a dial gauge instead of marks: **Settings > AI Model > Judge by > Gauge Reader**, then set the limits on the **Gauge Reader** page. It uses `weights/gauge_epoch-100.pt`, which finds the dial's Center, Start, End and needle Tip; the value comes from the needle's angle.

| 1. Reading and judging | 2. Comparing days |
|---|---|
| ![Gauge reading demo](docs/gifs/gauge_reading.gif) | ![Gauge data demo](docs/gifs/gauge_data.gif) |
| **Monitor** tab: the value is read from the needle and checked against MIN and MAX. Out of spec is NG, and the image is saved tagged OVER or UNDER. | **Gauge Data** tab: a box plot for each box from every reading of the day. Tap up to 3 days to compare them in different colours; **Export** copies a date range to a USB drive. |

Recorded on the station's screen (1024x768) with the live camera, the retrained model `gauge_vacuumbag_I.pt` and the job's real readings. The Monitor part runs at 2x speed.

| Setting | Meaning |
|---|---|
| Value at Start / End | What the dial shows at the left / right end of its scale (default 0.1 and 0 MPa) |
| Unit | Shown after the value |
| MIN / MAX | The OK range, limits included |

- **In range:** OK. **Over MAX or under MIN:** NG, with tower light, buzzer, relay and NG count, like a missing Required Mark.
- **No reading** (any of the four points not found): STANDBY, never NG.
- **Images:** saved to the Log tab, annotated and tagged OVER or UNDER: one when it goes out of spec, and one more if it swings straight from OVER to UNDER or back. A gauge that stays out of spec saves nothing more.
- **Position check:** Start must be on the left of Center and End on its right, and the Tip on the dial (its distance from Center is checked, so a long pointer may reach past Start or End). Position decides the name: a scale end the model calls End on the left is treated as Start, and the reverse. If no set of points fits, the job shows STANDBY with a note.
- **Measurement:** counted from End to Tip, where End to Start is 100%. With the default settings, End is 0 and Start is 0.1 MPa.
- **Gauge Data tab** (gauge jobs only): one reading a second is saved to `gauge_logs/<part>/YYYY_MM_DD_log.csv` (Timestamp, Converted Value, QR Code Data). The tab shows a box plot for Box No.1-43 and each box's average from every reading of the chosen day. Tap up to 3 days in the Days list to compare them side by side, one colour per day. **Export** copies a From-To date range to a USB drive, one CSV file per day, in a new `gauge_export/` folder. The box number comes from the QR label in view.
- Set an ROI around the gauge so it fills the model's view. If the camera is mounted upside down, turn on mirror and flip under Settings > Camera.

The Train tab's **Training Options** set the augmentation preset, flips and epochs, with a preview of what the trainer sees.

## Features

- **Live detection:** Ultralytics YOLO runs on the Jetson GPU (CUDA). You can filter by confidence, class and a maximum number of detections.
- **Judgement and outputs:**
  - OK / NG / STANDBY, using one or two target classes combined with AND / OR.
  - PATLITE LR6-USB tower light: green = OK, red = NG, yellow = STANDBY.
  - NG alarm buzzer, with a short beep on OK.
  - A state hold time (default 1 s) stops the light and buzzer from flickering.
- **OK / NG cycle counters:** large tiles that are saved across restarts.
- **Face-scan NG reset (optional):** an NG stays on until an allowed person shows their face at a ZKTeco face scanner (e.g. SpeedFace-V3L) on the LAN. Each reset is logged with who did it. See [Face scanner NG reset](#face-scanner-ng-reset-zkteco).
- **Log tab:**
  - Every NG is saved as an image, grouped by part number.
  - Thumbnails open a full-screen view with pinch-to-zoom.
- **Job Change:**
  - One job per part number stores the model, filters and target classes.
  - Jobs are switched with touch tiles or a barcode scanned by the camera (Code 39 / AIM extended).
- **Capture and Train:**
  - **Capture** saves frames with YOLO labels.
  - The Train tab lets you draw, delete and correct boxes, and fine-tune the model on the device.
  - **Training Options**: augmentation preset (Off / Light / Strong), mirror and upside-down flips (off by default), any rotation (0-360°), epochs, and a preview of the images exactly as the trainer sees them.
  - **Pose datasets** (Make Pose Dataset): after each box, tap its named keypoints (default head, tail). Training then makes a YOLO-pose model, starting from `weights/yolo11n-pose.pt` (downloaded once), for the Orientation tool.
- **Kiosk mode:**
  - Starts full screen on boot through a systemd user service.
  - Reloads the last job automatically.

## Train a pose (Orientation) model on a GPU server

Training a pose model on the Jetson runs out of memory when the desktop, an editor and a browser are open (7.5 GB shared by CPU and GPU). Train on a GPU machine such as a DGX Spark instead, then copy the model back. Neither tool needs the app's Qt interface.

```bash
git clone git@github.com:natn2014/UniversalV1.git && cd UniversalV1
python3 -m venv .venv && .venv/bin/pip install ultralytics opencv-python-headless pyyaml numpy
# Datasets from the head-up photos in mirror_base_img/ (head = top of the centred part)
.venv/bin/python tools/augment_pose_dataset.py mirror_base_img datasets/mirror_base_pose --auto-head-up
.venv/bin/python tools/augment_pose_dataset.py mirror_base_img datasets/mirror_base_pose_light --auto-head-up --light=-30,30
# Model A: turned copies, from yolo11n-pose. Model B: + lighting copies, fine-tuned from A.
.venv/bin/python tools/train_pose.py datasets/mirror_base_pose --name model_a --epochs 100
.venv/bin/python tools/train_pose.py datasets/mirror_base_pose_light --name model_b --epochs 30 \
    --model datasets/mirror_base_pose/runs/model_a/weights/best.pt
```

- `augment_pose_dataset.py` adds ±1-5° turned copies (`--angles`) and, with `--light=-30,30`, darker / brighter copies, turning each label with its image. Photos already labelled in the Train tab keep their labels.
- `train_pose.py` writes `data.yaml` as the Train tab does and trains with **Any rotation (0-360°)** on. An interrupted run resumes from its `last.pt`.
- Copy `datasets/<set>/runs/<name>/weights/best.pt` to the Jetson and choose it with **Browse…** in the Orientation tool. Judge a model by the tool's angle error on real parts; with two keypoints the pose mAP score is lenient.

## Hardware

| Item | Used here |
|---|---|
| Computer | NVIDIA Jetson Orin Nano (JetPack, CUDA 13) |
| Camera | USB UVC camera (V4L2) |
| Tower light | PATLITE LR6-USB (VID `191a`, PID `8003`) |
| Display | 1024×768 touch panel (ILITEK multi-touch) |
| Face scanner *(optional)* | ZKTeco SpeedFace-V3L on the LAN (PoE switch), for NG reset |

## Network (PoE switch)

The Jetson, the two IP cameras, the relay board and the face scanner all plug into one PoE switch, for example a TP-Link **TL-SG1008MP**. That switch is unmanaged: **it needs no configuration**.

What you do set up:

| Device | Fixed IP | Power |
|---|---|---|
| Jetson | `192.168.1.10` (`nmcli`) | Its own adapter (a PoE port is safe; it gets no power from it) |
| Camera 1 / Camera 2 | `192.168.1.101` / `.102` | PoE |
| Relay board | `192.168.1.201` | PoE version: PoE; otherwise its own supply |
| Face scanner | `192.168.1.150` | 12 V adapter (or a PoE splitter) |

- All on one subnet, mask `255.255.255.0`. There is no DHCP server, so every IP is fixed.
- **Clashes:** a new ZKTeco scanner is usually at `.201`, the relay board's address, so change it first. Dahua cameras all start at the same address, so set them up one at a time.
- Internet is only needed to install or update (Wi-Fi, or a router on a spare port).

Steps, `nmcli` commands and a ping check: [deploy/INSTALL.md](deploy/INSTALL.md#network-one-poe-switch-tp-link-tl-sg1008mp).

## This station: devices and logins

The devices on this Jetson's network (checked 2026-12-01). Two stations on their own PoE switch, each with its own IP camera, vacuum solenoid and PATLITE tower; one face scanner and one relay board for both. The line puts the **LH glass on the right table and the RH glass on the left**, so Station 1 is labelled **Right** and Station 2 **Left** (`station_name` in each settings file).

| Device | IP | Login | Notes |
|---|---|---|---|
| Station 1 "Right" camera (Imou / Dahua `IPC-F22`) | `192.168.1.109` (fixed) | user `admin`, password `admincctv1234` | Set from DHCP to `.109` over ONVIF. Main stream 1920 × 1080 H.264, **15 fps** |
| Station 2 "Left" camera (Imou / Dahua `IPC-F22`) | `192.168.1.108` | user `admin`, password `admincctv1234` | Factory address. Main stream 1920 × 1080 H.264, **15 fps** |
| Relay board (Waveshare Modbus POE ETH, 8 DI / 8 DO) | `192.168.1.254` | | Modbus RTU over TCP, port 4196, address 1 |
| Face scanner (ZKTeco SpeedFace-V3L) | `192.168.1.201` | | ADMS push to the Jetson, port 8088. Its firmware always uses HTTPS; the app accepts that |
| Jetson | `192.168.1.111` (fixed, wired) | | Internet over Wi-Fi only |

- The camera's label "safety code" no longer works: use the password above. A new Imou camera must first be given a password (Imou Life app, or Dahua ConfigTool).
- Dahua / Imou cameras lock the login for about 30 minutes after 5 wrong passwords. Imou cameras have no web page; their settings are reachable over ONVIF.
- **At boot** both stations start by themselves with the job **D92_QUARTER_GLASS** and start inspecting (each station's last job; Settings > Camera > *Start inspecting when the app opens*). With no glass in view a station shows STANDBY, not NG. AI rate: 3 checks/s per station. `./deploy/install.sh --check` lists the stations, their jobs and towers.
- **Tower lights:** with Tower set to *Auto (USB order)*, the tower in the first USB port (e.g. `1-2.1`) goes to Station 1 and the next to Station 2. To pin them: Settings > Tower & Buzzer on each station, pick its **USB port**, press **Identify** (that tower flashes yellow and beeps), then Save. A station never uses the other station's tower.

### Relay I/O and vacuum hold

Set on Station 1 > Settings > Relay I/O:

| Channel | Station 1 "Right" | Station 2 "Left" |
|---|---|---|
| Trigger (judge now) | DI1 | DI2 |
| OK signal | DO1 | DO2 |
| Vacuum solenoid (role *Vacuum (hold part)*) | DO3 | DO4 |

The cycle on each table (Part Check with `side_order` = `back_first`):
1. The glass is placed **back side up**. The AI sees it for 0.5 s → **vacuum ON**.
2. **Trigger** → the back is judged.
   - 3/3 sponges → "Back OK — turn the glass over", vacuum **OFF**.
   - Sponge missing → **NG**: tower alarm, vacuum stays **ON** (glass locked) until an allowed face scan, then OFF.
3. The front shows → vacuum **ON** → **Trigger** → **OK**: OK DO on, vacuum **OFF**.
4. A released glass is not grabbed again. The next grab is a new glass (no glass for 1 s), or the front after a good back.

- A trigger while no glass is held is ignored.
- **Only a glass inside the station's ROI counts.** Monitor > **Set ROI** limits the Part Check (and every image tool) to that area, so a glass carried past the table doesn't switch the vacuum on. Draw it once on each station: each keeps its own ROI in the job (`roi` for Station 1, `roi_s2` for Station 2).
- When the app stops, or the board connection drops, every output goes OFF, so a locked NG glass is released too. The NG is still counted and logged.

## Installation

On a Jetson Orin Nano (Ubuntu 24.04 / JetPack, CUDA 13), the installer does everything in a checked order and sets up the start at boot:

```bash
git clone https://github.com/natn2014/UniversalV1.git ~/dev/UniversalV1
cd ~/dev/UniversalV1
./deploy/install.sh
```

Run it as the user the kiosk runs as, not with `sudo`; it asks for the sudo password itself. **See [deploy/INSTALL.md](deploy/INSTALL.md)** for the 12 steps, resuming after a failure (`--from N`), checking an install (`--check`) and the day-to-day commands.

What it sets up, in this order:
- **System packages:** zbar, Tesseract, the Qt/X11 libraries and fonts with Thai.
- **The tower light's udev rule**, and the face scanner's port in the firewall (only if `ufw` is on).
- **Python packages:** PyTorch with CUDA (first, checked on the GPU), OpenCV *headless*, Ultralytics, PySide6, the OCR modules and pyzk (face scanner). Versions are pinned in `deploy/constraints-jetson.txt`.
- **Power mode 25 W and the fan profile `cool`** (faster fan; it still follows the temperature).
- **Start at boot:** automatic login and the `universalv1` service.

> Install `opencv-python-headless`, not `opencv-python`. The non-headless build brings its own Qt plugins, and they clash with PySide6. The installer removes the `opencv-python` that Ultralytics pulls in.

## Running

After the install and a reboot, the app starts by itself: the desktop logs in, the app opens full screen, loads the last job and starts inspecting.

To run it by hand (with the service stopped):

```bash
systemctl --user stop universalv1
.venv/bin/python main.py
```

Choose a model and camera in **Settings**, or pick a job in **Job Change**. Inspection starts on its own when the app opens with a job (Settings > Camera > *Start inspecting when the app opens*), or press **Start** on the Monitor tab.

## Face scanner NG reset (ZKTeco)

When this is on, an NG stays on the Monitor, the tower light and the NG relay output until an allowed person (a supervisor or QC) shows their face at a ZKTeco face scanner, for example the SpeedFace-V3L. The operator can't clear the NG from the screen. One scanner serves every station.

```
SpeedFace-V3L ──LAN── PoE switch ──LAN── Jetson Orin Nano (UniversalV1)
```

### Installation

1. **Network:**
   - Plug the scanner into the same switch as the Jetson. The V3L needs its 12 V adapter, or a PoE splitter.
   - On the scanner, set a fixed IP on the same subnet under **COMM > Ethernet**, e.g. `192.168.1.150`.
2. **Enrol faces:** on the scanner, open **User Mgt > New User**. Write down each supervisor's **user ID**.
3. **Connection:** choose one of these.
   - **ADMS push (recommended, nothing to install):** the scanner sends each scan to the Jetson. On the scanner, open **COMM > Cloud Server Setting** and set:
     - Server address: the Jetson's IP
     - Port: `8088`
     - HTTPS / domain name: off

     The scanner also sets its clock from the Jetson. `./deploy/install.sh` opens the port when the firewall is on (step 3).
   - **TCP/IP SDK:** the Jetson connects to the scanner on port 4370, using pyzk, which `./deploy/install.sh` installs (step 9).
4. **In the app:** on Station 1, open **Settings > Relay I/O > Face Scanner (NG reset)**:
   1. Tick **Reset NG with the face scanner**.
   2. Pick the **Connection**. For ADMS push, the card shows the server address and port to type into the scanner. For SDK, type the scanner's IP, port `4370` and comm key (`0` = none).
   3. Enter the **Allowed IDs**, for example `1, 5`. Leave it empty to allow anyone enrolled on the scanner.
   4. Press **Save**.
5. **Check:** the status line in the card turns green ("Face scanner: connected …"). With ADMS push this takes up to about 30 s after the scanner's setting is saved.

### Using it

| What happens | What you see |
|---|---|
| A part is judged NG | The Monitor holds **NG** and shows "NG: scan face to reset". The Confirm NG button is hidden. |
| An allowed person scans their face | The station goes back to **STANDBY**. The status bar shows "NG reset by Somchai (ID 5)." |
| A person who isn't allowed scans | "… is not allowed to reset NG." The NG stays. |
| A face is scanned when there is no NG | "No NG to reset." |
| The scanner is offline | The prompt says "(scanner offline)". |

- **Two stations:** a scan resets the station shown on screen. If that station isn't NG, it resets the only station that is. If both are NG and neither is on screen, tap the station to reset, then scan again.
- **Reset log:** every reset is saved to `ng_logs/ng_resets.csv` with the time, station, job, user ID and name. Open it in Excel or LibreOffice.
- **Old scans don't count:** scans the scanner stored while it was offline, and scans older than 2 minutes, are ignored. Holding a face in front of the scanner counts once.
- **If the scanner is broken:** nobody can clear an NG. As a fallback, tick **Confirm NG button on screen works too** in the same card, or untick the face scanner, then Save.

More detail: [deploy/INSTALL.md](deploy/INSTALL.md), section "Face scanner NG reset".

## Start at boot (kiosk)

`./deploy/install.sh` sets this up (step 12): GDM automatic login, no screen lock, and the systemd user service `universalv1`. The service starts `deploy/run_app.sh` with the desktop session and restarts the app if it crashes.

```bash
systemctl --user status  universalv1    # running?
systemctl --user restart universalv1    # restart the app
systemctl --user stop    universalv1    # stop it (e.g. before running main.py by hand)
journalctl --user -u universalv1 -f     # service messages
tail -f logs/app.log                    # the app's output
./deploy/install.sh --check             # what is installed / missing
./deploy/install.sh --remove-service    # no more auto start
```

Only one copy of the app runs at a time: a second start says "already running" and exits (the camera and tower light can only be used by one).

## Project layout

| Path | Purpose |
|---|---|
| `main.py` | Entry point (`python3 main.py`); the application lives in `app/` |
| `app/main_window.py` | Main window: hosts the tabs and the cross-tab flows (switching jobs, barcode scan, shutdown) |
| `app/tabs/` | One widget per tab: Monitor, Settings, Tools, Job Change, Train, Log |
| `app/vision/` | Rule-based vision tools (no Qt): position, color, brightness, measure, OCR / code, outline, pattern search, blob count; the slow-tool thread and the total judgement |
| `app/context.py` | `AppContext`: state the tabs share (video worker, filters, current part, model, settings, tower light) |
| `app/camera.py`, `app/tower.py`, `app/judgement.py` | Camera + YOLO worker, tower light/buzzer controller, OK/NG decision and hold-time latch |
| `app/face_scanner.py` | ZKTeco face scanner (ADMS push server / pyzk SDK): who may reset an NG |
| `app/jobs.py`, `app/ng_log.py`, `app/settings.py`, `app/paths.py` | Saved jobs, NG image log, `app_settings.json`, data paths |
| `app/widgets/`, `app/theme.py` | Reusable widgets and dialogs; dark industrial stylesheet and icons |
| `patlite_lr6.py` | PATLITE LR6-USB driver (from [TowerLightUSB](https://github.com/natn2014/TowerLightUSB)) |
| `part_configs/<part>.json` | Saved jobs, one per part number |
| `*.pt`, `weights/` | YOLO models |
| `deploy/` | Installer (`install.sh`, guide `INSTALL.md`), pinned versions, the `universalv1` service and its launcher, tower light udev rule |
| `docs/` | User manuals, screenshots and demo GIFs (`docs/gifs/`) |
| `tools/record_demo_gifs.py` | Re-records the demo GIFs from the running app (live camera; uses scratch copies of all data) |
| `tools/make_tool_thumbs.py`, `tools/make_readme_gifs.py` | Draw the Tool Catalog example pictures (`app/assets/tool_thumbs/`) and record the vision-tool GIFs offscreen |
| `tools/code39.py` | Code 39 / Code 39 Extended label renderer (mock labels for demos and tests) |
| `.claude/skills/industrial-hmi-ui/` | Claude Code skill: this app's UI/UX design system (theme module `industrial_theme.py`, layout recipes) for reuse in other apps |
| `app_settings.json` *(runtime)* | Buzzer, hold time and OK/NG counters (git-ignored) |
| `ng_logs/` *(runtime)* | NG images, `ng_logs/<part>/<timestamp>.jpg` (git-ignored) |
| `captures/` *(runtime)* | **Capture** images and YOLO labels (git-ignored) |

## Troubleshooting

| Symptom | Check |
|---|---|
| "Tower Light: Not Connected" | Check the USB cable and the udev rule (`./deploy/install.sh --check`; install it with `--from 3`). Make sure no other copy of the app is running. |
| Camera does not open | Another process is using it: the service, a second app, or the barcode dialog. Stop it, then press **Scan Cameras** in Settings. |
| App restarts in a loop after boot | Run `journalctl --user -u universalv1` and look at `logs/app.log`. |
| App does not start after boot | `./deploy/install.sh --check`: automatic login and the service must both be on (`--from 12`). |
| First Start takes about 10 s | Normal. The GPU compiles its kernels on the first inference (Orin is compute capability 8.7). |
| Training is killed | The device ran out of RAM. Training already uses batch 8 and workers 0. Close other programs and stop the Monitor stream. |
| Face scanner stays "waiting for the scanner" | Check the scanner's Cloud Server Setting (the Jetson's IP, port 8088, HTTPS off), the LAN cable, and the firewall (`./deploy/install.sh --check`; open it with `--from 3`). Some firmware only has the SDK: switch the connection to TCP/IP SDK. |
| Face scan "ignored: the scanner's clock is … off" | Set the scanner's date and time (System > Date Time). With ADMS push it follows the Jetson's clock after it connects. |

---

## ภาษาไทย

[English](#universalv1--wire-harness-vision-inspection) · **ภาษาไทย**

ระบบตรวจสอบชุดสายไฟ (Wire Harness) ด้วยกล้อง ออกแบบหน้าจอแบบ Keyence ใช้กล้อง USB ร่วมกับโมเดล YOLO ตัดสินผล **OK / NG / STANDBY** และแสดงผลผ่านไฟสัญญาณ (Tower Light) PATLITE พร้อมเสียงเตือน ทำงานแบบเต็มจอ (Kiosk) บนจอสัมผัส ด้วยบอร์ด NVIDIA Jetson Orin Nano

📘 **คู่มือการใช้งาน:** [English](docs/USER_MANUAL_EN.md) · [ภาษาไทย](docs/USER_MANUAL_TH.md)

### ตัวอย่างการใช้งาน

บันทึกจากเครื่องจริง ด้วยกล้องจริงและชิ้นงานจริง

| 1. เปลี่ยนงานด้วยบาร์โค้ด | 2. ดูภาพ NG ย้อนหลัง |
|---|---|
| ![ตัวอย่างการสแกนบาร์โค้ด](docs/gifs/barcode.gif) | ![ตัวอย่างแท็บ Log](docs/gifs/log.gif) |
| **Job Change → Scan Barcode...** ถือฉลากไว้บนเส้นสีแดง ระบบอ่านรหัสชิ้นงาน แล้วโหลดงานหรือสร้างงานใหม่ | แท็บ **Log** แตะภาพย่อ ใช้ 2 นิ้วซูมที่จุดที่ตรวจพบ แตะ 2 ครั้งให้พอดีจอ |
| **3. ปรับค่าการตรวจจับ** | **4. แก้ไข Label สำหรับเทรน** |
| ![ตัวอย่างแท็บ Settings](docs/gifs/settings.gif) | ![ตัวอย่างแท็บ Train](docs/gifs/train.gif) |
| แท็บ **Settings** ค่า Confidence, Max Detections และ State hold time มีผลกับภาพสดทันที | แท็บ **Train** เลือกภาพ แตะกรอบ เลือกคลาสที่ถูกต้อง แล้วกด **Confirm** |

### เครื่องมือประมวลผลภาพ (แบบ Keyence IV4 / CV-X)

นอกจาก YOLO แล้ว แต่ละงานสามารถมี **เครื่องมือตรวจสอบภาพ** แบบกฎ (rule-based) ได้ เหมือนเครื่องมือของเซนเซอร์ภาพ Keyence IV4 / CV-X เครื่องมือแต่ละตัวตรวจสิ่งเดียวในพื้นที่ของตัวเอง แล้วรวมผลเป็น OK / NG (แบบ **AND** หรือ **OR** ร่วมกับ YOLO) ตั้งค่าได้ที่แท็บ **Tools**

| 1. Tool Catalog | 2. ดูดสี (Pick Color / Pick Gray) |
|---|---|
| ![ตัวอย่าง Tool Catalog](docs/gifs/tool_catalog.gif) | ![ตัวอย่างการดูดสี](docs/gifs/eyedropper.gif) |
| กด **Add Tool** เลือกหมวด แล้วเลือกเครื่องมือ ช่อง **Application Navigator** ด้านขวาอธิบายพร้อมภาพตัวอย่าง กด **Add** (หรือแตะ 2 ครั้ง) แล้วลากพื้นที่บนภาพ | แตะสี (หรือระดับความสว่าง) ที่ต้องการนับบนภาพ แตะจุดอื่นเพิ่มได้ ปรับด้วย **− Narrower / + Wider** ส่วนที่นับจะแสดงเป็นสีเหลืองทันที |
| **3. Pattern Search** | **4. สิ่งที่เครื่องมือนับ** |
| ![ตัวอย่าง Pattern Search](docs/gifs/pattern_search.gif) | ![ตัวอย่างพิกเซลที่นับ](docs/gifs/counted_pixels.gif) |
| สอนเครื่องหมาย 1 ตัว (ลากกรอบรอบมัน) ระบบจะค้นหาทุกตัวได้ทุกมุม พร้อมนับจำนวน คะแนน และมุม | Area, Edge Pixels, Blob Count และ Color Prohibit แสดงพิกเซลที่นับจริง เป็นสีเหลืองโปร่ง หรือสีแดงสำหรับสีต้องห้าม |

รายละเอียดเครื่องมือทั้งหมดอยู่ใน [core_function.md](core_function.md)

### การอ่านเกจ (Gauge Reader)

ตั้งค่าได้ที่ **ตั้งค่า > โมเดล AI > ตัดสินโดย > อ่านเกจ** แล้วกำหนดค่าในหน้า **อ่านเกจ** โปรแกรมใช้โมเดล `weights/gauge_epoch-100.pt`

| 1. การอ่านค่าและตัดสินผล | 2. เปรียบเทียบข้อมูลแต่ละวัน |
|---|---|
| ![ตัวอย่างการอ่านเกจ](docs/gifs/gauge_reading.gif) | ![ตัวอย่างแท็บ Gauge Data](docs/gifs/gauge_data.gif) |
| แท็บ **Monitor** อ่านค่าจากเข็มแล้วเทียบกับ MIN และ MAX หากเกินช่วงจะเป็น NG และบันทึกภาพพร้อมป้าย OVER หรือ UNDER | แท็บ **Gauge Data** แสดง Box plot ของแต่ละกล่องจากทุกค่าของวัน แตะเลือกได้สูงสุด 3 วันเพื่อเปรียบเทียบด้วยสีที่ต่างกัน และ **Export** คัดลอกข้อมูลตามช่วงวันที่ไปยัง USB |

บันทึกจากหน้าจอเครื่องจริง (1024x768) ด้วยกล้องจริง โมเดลที่เทรนใหม่ `gauge_vacuumbag_I.pt` และข้อมูลจริงของงาน ส่วนของ Monitor เล่นเร็ว 2 เท่า

- ค่าอยู่ระหว่าง MIN ถึง MAX (รวมค่าขอบ): OK
- เกิน MAX หรือต่ำกว่า MIN: NG พร้อมไฟสัญญาณ เสียงเตือน รีเลย์ และตัวนับ NG
- อ่านค่าไม่ได้: STANDBY ไม่นับเป็น NG
- ตรวจตำแหน่ง: Start ต้องอยู่ทางซ้ายของ Center และ End ต้องอยู่ทางขวา โดยใช้ตำแหน่งเป็นตัวกำหนดชื่อ หากโมเดลตรวจพบ End ทางซ้ายจะถือเป็น Start และในทางกลับกัน ส่วน Tip ตรวจจากระยะห่างจาก Center (เข็มยาวอาจเลยตำแหน่ง Start หรือ End ได้)
- ส่งออกข้อมูล: แท็บ **Gauge Data** กด **Export** เลือกวันที่เริ่มต้น วันที่สิ้นสุด และไดรฟ์ USB ระบบคัดลอกไฟล์ CSV วันละ 1 ไฟล์ไปยังโฟลเดอร์ใหม่ `gauge_export/`
- การวัด: นับจาก End ไปยัง Tip โดย End ถึง Start เท่ากับ 100% ค่าเริ่มต้นคือ End = 0 และ Start = 0.1 MPa
- บันทึกภาพลงแท็บ Log พร้อมป้าย OVER หรือ UNDER เมื่อค่าออกนอกช่วง 1 ภาพ และอีก 1 ภาพเมื่อค่าเปลี่ยนจาก OVER เป็น UNDER หรือกลับกันโดยตรง

### ความสามารถหลัก

- **ตรวจจับแบบเรียลไทม์:** ใช้ Ultralytics YOLO บน GPU ของ Jetson (CUDA) กรองผลได้ตามค่าความมั่นใจ (Confidence) คลาส และจำนวนสูงสุดที่ตรวจจับ
- **การตัดสินผลและสัญญาณ:**
  - ตัดสิน OK / NG / STANDBY จากคลาสเป้าหมาย 1–2 คลาส (เงื่อนไข AND / OR)
  - ไฟสัญญาณ PATLITE LR6-USB: เขียว = OK, แดง = NG, เหลือง = STANDBY
  - Buzzer เตือนเมื่อ NG และเสียงบี๊บสั้นเมื่อ OK
  - มีเวลาคงสถานะ (ค่าเริ่มต้น 1 วินาที) ป้องกันไฟและเสียงกะพริบไปมา
- **ตัวนับรอบ OK / NG:** ตัวเลขขนาดใหญ่ ค่าไม่หายเมื่อรีสตาร์ท
- **รีเซ็ต NG ด้วยการสแกนหน้า (เลือกใช้ได้):** NG จะค้างอยู่จนกว่าผู้มีสิทธิ์สแกนหน้าที่เครื่อง ZKTeco (เช่น SpeedFace-V3L) ที่ต่อผ่าน LAN ทุกการรีเซ็ตบันทึกว่าใครเป็นผู้รีเซ็ต ดูหัวข้อ **รีเซ็ต NG ด้วยเครื่องสแกนหน้า**
- **แท็บ Log:**
  - บันทึกภาพทุกครั้งที่เกิด NG แยกตามรหัสชิ้นงาน
  - แตะภาพย่อเพื่อดูภาพเต็มจอ และซูมด้วย 2 นิ้วได้
- **เปลี่ยนงาน (Job Change):**
  - งาน 1 งานต่อรหัสชิ้นงาน เก็บโมเดล ค่ากรอง และคลาสเป้าหมาย
  - เลือกงานด้วยปุ่มบนจอ หรือสแกนบาร์โค้ดผ่านกล้อง (Code 39 / AIM extended)
- **Capture และ Train:**
  - ปุ่ม **Capture** บันทึกภาพพร้อม Label รูปแบบ YOLO
  - แท็บ Train ใช้วาด ลบ และแก้ไขคลาสของกรอบ และเทรนโมเดลต่อ (Fine-tune) บนเครื่องได้
  - **Training Options:** เลือก Augmentation (Off / Light / Strong), กลับภาพซ้าย-ขวา / บน-ล่าง (ปิดไว้เป็นค่าเริ่มต้น), หมุนได้ทุกมุม (0-360°), จำนวน Epoch และดูตัวอย่างภาพที่ใช้เทรนจริง
  - **ชุดข้อมูล Pose** (Make Pose Dataset): หลังวาดกรอบ ให้แตะจุดที่มีชื่อ (ค่าเริ่มต้น head, tail) การเทรนจะสร้างโมเดล YOLO-pose โดยเริ่มจาก `weights/yolo11n-pose.pt` (ดาวน์โหลดครั้งเดียว) สำหรับเครื่องมือ Orientation (AI) ที่ตรวจว่าชิ้นงานหันถูกทาง
- **โหมด Kiosk:**
  - เปิดเต็มจอเองเมื่อบูตเครื่อง ผ่าน systemd user service
  - โหลดงานล่าสุดให้อัตโนมัติ

### เทรนโมเดล Pose (Orientation) บนเครื่อง GPU

การเทรนโมเดล Pose บน Jetson หน่วยความจำไม่พอเมื่อเปิดหน้าจอ โปรแกรมแก้ไข และเบราว์เซอร์อยู่ (CPU และ GPU ใช้ RAM 7.5 GB ร่วมกัน) ให้เทรนบนเครื่อง GPU เช่น DGX Spark แล้วคัดลอกโมเดลกลับมา คำสั่งอยู่ในหัวข้อ **Train a pose (Orientation) model on a GPU server** ด้านบน ได้ไฟล์ `datasets/<ชุดข้อมูล>/runs/<ชื่อ>/weights/best.pt` แล้วเลือกด้วยปุ่ม **Browse…** ในเครื่องมือ Orientation

### อุปกรณ์

| อุปกรณ์ | รุ่นที่ใช้ |
|---|---|
| คอมพิวเตอร์ | NVIDIA Jetson Orin Nano (JetPack, CUDA 13) |
| กล้อง | กล้อง USB แบบ UVC (V4L2) |
| ไฟสัญญาณ | PATLITE LR6-USB (VID `191a`, PID `8003`) |
| จอแสดงผล | จอสัมผัส 1024×768 (ILITEK รองรับหลายนิ้ว) |
| เครื่องสแกนหน้า *(เลือกใช้ได้)* | ZKTeco SpeedFace-V3L ต่อ LAN (ผ่าน PoE switch) สำหรับรีเซ็ต NG |

### เครือข่าย (PoE switch)

Jetson กล้อง IP 2 ตัว บอร์ดรีเลย์ และเครื่องสแกนหน้า เสียบเข้า PoE switch ตัวเดียวกัน เช่น TP-Link **TL-SG1008MP** ซึ่งเป็น switch แบบ unmanaged **ไม่ต้องตั้งค่าอะไร**

สิ่งที่ต้องตั้งค่า:

| อุปกรณ์ | IP คงที่ | ไฟเลี้ยง |
|---|---|---|
| Jetson | `192.168.1.10` (`nmcli`) | อะแดปเตอร์ของตัวเอง (เสียบพอร์ต PoE ได้ ไม่มีไฟจ่ายเข้า) |
| กล้อง 1 / กล้อง 2 | `192.168.1.101` / `.102` | PoE |
| บอร์ดรีเลย์ | `192.168.1.201` | รุ่น PoE ใช้ PoE ไม่ใช่รุ่น PoE ใช้อะแดปเตอร์ |
| เครื่องสแกนหน้า | `192.168.1.150` | อะแดปเตอร์ 12 V (หรือ PoE splitter) |

- ทุกเครื่องอยู่วงเดียวกัน mask `255.255.255.0` ไม่มี DHCP จึงต้องตั้ง IP คงที่ทุกเครื่อง
- **IP ซ้ำ:** เครื่องสแกน ZKTeco ใหม่มักตั้งมาที่ `.201` ซึ่งตรงกับบอร์ดรีเลย์ ให้เปลี่ยนก่อน กล้อง Dahua ทุกตัวออกจากโรงงานด้วย IP เดียวกัน ให้ตั้งทีละตัว
- ใช้อินเทอร์เน็ตเฉพาะตอนติดตั้ง / อัปเดต (Wi-Fi หรือเสียบเราเตอร์ที่พอร์ตว่าง)

ขั้นตอน คำสั่ง `nmcli` และการ ping ตรวจสอบ: [deploy/INSTALL.md](deploy/INSTALL.md#network-one-poe-switch-tp-link-tl-sg1008mp)

### เครื่องนี้: อุปกรณ์และรหัสผ่าน

ไลน์นี้วางกระจก LH ที่โต๊ะขวา และ RH ที่โต๊ะซ้าย จึงตั้งชื่อสถานี 1 = **Right** และสถานี 2 = **Left**

| อุปกรณ์ | IP | การเข้าระบบ / หมายเหตุ |
|---|---|---|
| กล้องสถานี 1 "Right" (Imou / Dahua) | `192.168.1.109` (ตั้งค่าคงที่) | ผู้ใช้ `admin` รหัสผ่าน `admincctv1234` · H.264 15 fps |
| กล้องสถานี 2 "Left" (Imou / Dahua) | `192.168.1.108` | ผู้ใช้ `admin` รหัสผ่าน `admincctv1234` · H.264 15 fps |
| บอร์ดรีเลย์ Waveshare (8 DI / 8 DO) | `192.168.1.254` | Modbus RTU over TCP พอร์ต 4196 |
| เครื่องสแกนหน้า ZKTeco | `192.168.1.201` | ADMS push มาที่ Jetson พอร์ต 8088 |
| Jetson | `192.168.1.111` (ค่าคงที่) | อินเทอร์เน็ตผ่าน Wi-Fi |

กรอกรหัสผ่านผิด 5 ครั้ง กล้องจะล็อกการเข้าระบบประมาณ 30 นาที

- **เปิดเครื่อง:** ทั้งสองสถานีเปิดเองพร้อมงาน **D92_QUARTER_GLASS** และเริ่มตรวจทันที ถ้าไม่มีกระจกในภาพจะแสดง STANDBY ไม่ใช่ NG
- **ไฟทาวเวอร์:** ถ้าตั้งเป็น *อัตโนมัติ (ตามพอร์ต USB)* ตัวที่เสียบพอร์ต USB แรกเป็นของสถานี 1 ตัวถัดไปเป็นของสถานี 2 หรือเลือกพอร์ตเองที่ ตั้งค่า > ไฟทาวเวอร์ แล้วกด **ระบุตัว**

**รีเลย์และสุญญากาศ:**

| | สถานี 1 "Right" | สถานี 2 "Left" |
|---|---|---|
| ทริกเกอร์ (ตัดสิน) | DI1 | DI2 |
| สัญญาณ OK | DO1 | DO2 |
| โซลินอยด์สุญญากาศ | DO3 | DO4 |

1. วางกระจก**หงายด้านหลังขึ้น** → AI เห็น 0.5 วินาที → **ดูดยึด**
2. **ทริกเกอร์** → ตรวจด้านหลัง
   - ฟองน้ำครบ 3/3 → "ด้านหลังผ่าน — พลิกกระจก" และ**ปล่อย**
   - ไม่ครบ → **NG** ไฟทาวเวอร์เตือน กระจกถูก**ยึดค้าง**จนกว่าผู้มีสิทธิ์สแกนหน้า
3. พลิกเป็นด้านหน้า → ดูดยึด → **ทริกเกอร์** → **OK** สัญญาณ DO OK ออก และปล่อยกระจก

ถ้าปิดโปรแกรมหรือบอร์ดรีเลย์หลุด เอาต์พุตทั้งหมดจะดับ (กระจก NG จะถูกปล่อยด้วย)

**นับเฉพาะกระจกที่อยู่ใน ROI ของสถานีนั้น:** หน้าตรวจ > **กำหนด ROI** จำกัดพื้นที่ตรวจ (รวมเครื่องมือภาพทุกตัว) กระจกที่ถือผ่านนอกพื้นที่จะไม่ทำให้สุญญากาศทำงาน ต้องวาด ROI แยกในแต่ละสถานี

### การติดตั้ง

บน Jetson Orin Nano (Ubuntu 24.04 / JetPack, CUDA 13) ใช้สคริปต์ติดตั้ง ซึ่งติดตั้งทีละขั้นตามลำดับที่ตรวจสอบแล้ว และตั้งค่าให้เปิดโปรแกรมเองเมื่อบูตเครื่อง:

```bash
git clone git@github.com:natn2014/UniversalV1.git ~/dev/UniversalV1
cd ~/dev/UniversalV1
git checkout imageprocessing
# คัดลอกไฟล์โมเดลที่ไม่อยู่ใน git เช่น weights/MarkV9_best.pt
./deploy/install.sh
sudo reboot
```

ให้รันด้วยผู้ใช้ที่ใช้งานเครื่อง (ไม่ต้องใส่ `sudo` สคริปต์จะถามรหัสผ่านเอง) **ดูรายละเอียดใน [deploy/INSTALL.md](deploy/INSTALL.md)** ทั้ง 12 ขั้นตอน การติดตั้งต่อหลังแก้ปัญหา (`--from N`) และการตรวจสอบ (`--check`)

### การเปิดใช้งาน

หลังติดตั้งและรีบูต โปรแกรมจะเปิดเอง (Login อัตโนมัติ เปิดเต็มจอ โหลดงานล่าสุด และเริ่มตรวจทันที)

เปิดเองด้วยมือ (หยุด service ก่อน):

```bash
systemctl --user stop universalv1
.venv/bin/python main.py
```

### รีเซ็ต NG ด้วยเครื่องสแกนหน้า (ZKTeco)

เมื่อเปิดใช้งาน NG จะค้างอยู่บนหน้า Monitor ไฟสัญญาณ และเอาต์พุตรีเลย์ NG จนกว่าผู้มีสิทธิ์ (หัวหน้างานหรือ QC) จะสแกนหน้าที่เครื่อง ZKTeco เช่น SpeedFace-V3L ผู้ปฏิบัติงานไม่สามารถกดเคลียร์ NG บนจอเองได้ เครื่องสแกน 1 เครื่องใช้ได้กับทุกสถานี

```
SpeedFace-V3L ──LAN── PoE switch ──LAN── Jetson Orin Nano (UniversalV1)
```

**การติดตั้ง**

1. **เครือข่าย:**
   - เสียบเครื่องสแกนเข้า switch ตัวเดียวกับ Jetson (V3L ใช้อะแดปเตอร์ 12 V หรือ PoE splitter)
   - ตั้ง IP คงที่ในวงเดียวกันที่เครื่องสแกน เมนู **COMM > Ethernet** เช่น `192.168.1.150`
2. **ลงทะเบียนหน้า:** ที่เครื่องสแกน เมนู **User Mgt > New User** จด **User ID** ของหัวหน้างานแต่ละคนไว้
3. **การเชื่อมต่อ:** เลือกแบบใดแบบหนึ่ง
   - **ADMS push (แนะนำ ไม่ต้องติดตั้งเพิ่ม):** เครื่องสแกนส่งผลการสแกนมาที่ Jetson ที่เครื่องสแกน เมนู **COMM > Cloud Server Setting** ตั้งค่า:
     - Server address: IP ของ Jetson
     - Port: `8088`
     - HTTPS / domain name: ปิด

     เครื่องสแกนจะตั้งเวลาตาม Jetson ด้วย `./deploy/install.sh` จะเปิดพอร์ตให้เองถ้า firewall เปิดอยู่ (ขั้นที่ 3)
   - **TCP/IP SDK:** Jetson เชื่อมต่อไปที่เครื่องสแกนพอร์ต 4370 ด้วย pyzk ซึ่ง `./deploy/install.sh` ติดตั้งให้แล้ว (ขั้นที่ 9)
4. **ในโปรแกรม:** ที่สถานี 1 ไปที่ **ตั้งค่า > รีเลย์ I/O > เครื่องสแกนหน้า (รีเซ็ต NG)**
   1. ติ๊ก **รีเซ็ต NG ด้วยเครื่องสแกนหน้า**
   2. เลือก **การเชื่อมต่อ** ถ้าเป็น ADMS push การ์ดจะแสดง Server address และพอร์ตที่ต้องใส่ในเครื่องสแกน ถ้าเป็น SDK ให้ใส่ IP ของเครื่องสแกน พอร์ต `4370` และ Comm key (`0` = ไม่มี)
   3. ใส่ **ID ที่มีสิทธิ์** เช่น `1, 5` (ว่าง = ทุกคนที่ลงทะเบียนในเครื่องสแกน)
   4. กด **บันทึก**
5. **ตรวจสอบ:** บรรทัดสถานะในการ์ดเป็นสีเขียว ("เครื่องสแกนหน้า: เชื่อมต่อแล้ว …") แบบ ADMS push อาจใช้เวลาประมาณ 30 วินาทีหลังบันทึกค่าที่เครื่องสแกน

**การใช้งาน**

| เหตุการณ์ | สิ่งที่เห็น |
|---|---|
| ชิ้นงานเป็น NG | หน้า Monitor ค้าง **NG** และขึ้น "NG: สแกนหน้าเพื่อรีเซ็ต" ปุ่มยืนยัน NG จะถูกซ่อน |
| ผู้มีสิทธิ์สแกนหน้า | สถานีกลับเป็น **STANDBY** แถบสถานะขึ้น "รีเซ็ต NG โดย Somchai (ID 5)" |
| ผู้ไม่มีสิทธิ์สแกน | "… ไม่มีสิทธิ์รีเซ็ต NG" และ NG ยังค้างอยู่ |
| สแกนตอนไม่มี NG | "ไม่มี NG ให้รีเซ็ต" |
| เครื่องสแกนไม่เชื่อมต่อ | ข้อความขึ้น "(เครื่องสแกนไม่เชื่อมต่อ)" |

- **2 สถานี:** การสแกนจะรีเซ็ตสถานีที่แสดงบนจอ ถ้าสถานีนั้นไม่เป็น NG จะรีเซ็ตสถานีเดียวที่เป็น NG ถ้าเป็น NG ทั้งสองสถานีและไม่ได้แสดงอยู่บนจอ ให้แตะเลือกสถานีก่อน แล้วสแกนอีกครั้ง
- **บันทึกการรีเซ็ต:** ทุกการรีเซ็ตบันทึกใน `ng_logs/ng_resets.csv` (เวลา สถานี งาน User ID ชื่อ) เปิดด้วย Excel หรือ LibreOffice ได้
- **ไม่นับการสแกนเก่า:** การสแกนที่เครื่องเก็บไว้ตอนออฟไลน์ และที่เก่ากว่า 2 นาทีจะไม่ถูกนับ ยืนหน้าเครื่องค้างไว้นับครั้งเดียว
- **ถ้าเครื่องสแกนเสีย:** จะไม่มีใครเคลียร์ NG ได้ ให้ติ๊ก **ปุ่มยืนยัน NG บนจอใช้ได้ด้วย** ในการ์ดเดียวกัน หรือเอาติ๊กเครื่องสแกนหน้าออก แล้วกดบันทึก

รายละเอียดเพิ่มเติม: [deploy/INSTALL.md](deploy/INSTALL.md) หัวข้อ "Face scanner NG reset"

### เปิดโปรแกรมอัตโนมัติเมื่อบูตเครื่อง (Kiosk)

`./deploy/install.sh` ตั้งค่าให้แล้ว (ขั้นที่ 12): Login อัตโนมัติ ไม่ล็อกหน้าจอ และ service `universalv1`

คำสั่งที่ใช้บ่อย:

```bash
systemctl --user status  universalv1    # ดูสถานะ
systemctl --user restart universalv1    # รีสตาร์ทโปรแกรม
systemctl --user stop    universalv1    # หยุดก่อนเปิด main.py เอง
journalctl --user -u universalv1 -f     # ดู Log ของ service
tail -f logs/app.log                    # ดู Log ของโปรแกรม
./deploy/install.sh --check             # ตรวจว่าติดตั้งครบหรือไม่
```

> โปรแกรมเปิดได้ครั้งละ 1 ตัว ถ้าเปิดซ้ำจะแจ้งว่า "already running" แล้วปิดตัวเอง (กล้องและไฟสัญญาณใช้ได้ครั้งละโปรแกรมเดียว)

### การแก้ปัญหาเบื้องต้น

| อาการ | วิธีตรวจสอบ |
|---|---|
| "Tower Light: Not Connected" | ตรวจสาย USB และกฎ udev (`./deploy/install.sh --check` ติดตั้งด้วย `--from 3`) และตรวจว่าไม่มีโปรแกรมอื่นเปิดค้างอยู่ |
| ไม่เปิดเองหลังบูต | `./deploy/install.sh --check` ต้องเปิด Login อัตโนมัติและ service (`--from 12`) |
| กล้องไม่เปิด | มีโปรแกรมอื่นใช้กล้องอยู่ (service, โปรแกรมที่เปิดซ้อน หรือหน้าต่างสแกนบาร์โค้ด) ให้ปิดก่อน แล้วกด **Scan Cameras** ในหน้า Settings |
| กด Start ครั้งแรกช้าประมาณ 10 วินาที | เป็นเรื่องปกติ GPU ต้องคอมไพล์ในการประมวลผลครั้งแรก |
| โปรแกรมถูกปิดระหว่างเทรน | หน่วยความจำ (RAM) ไม่พอ ให้หยุด Monitor และปิดโปรแกรมอื่นก่อนเทรน |
| เครื่องสแกนหน้าขึ้น "รอเครื่องสแกน" ค้าง | ตรวจ Cloud Server Setting ของเครื่องสแกน (IP ของ Jetson พอร์ต 8088 ปิด HTTPS) สาย LAN และ firewall (`./deploy/install.sh --check` เปิดพอร์ตด้วย `--from 3`) เฟิร์มแวร์บางรุ่นมีแค่ SDK ให้เปลี่ยนการเชื่อมต่อเป็น TCP/IP SDK |
| สแกนหน้าแล้วขึ้นว่านาฬิกาเครื่องสแกนคลาด | ตั้งวันที่ / เวลาของเครื่องสแกน (System > Date Time) ถ้าใช้ ADMS push เครื่องจะตั้งเวลาตาม Jetson เองหลังเชื่อมต่อ |
