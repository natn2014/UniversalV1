# Development record: D92 quarter glass line (branch `d92-part-check-seg`)

What was built and changed for the two-station D92 line on the Jetson, why, and what was measured.
Newest entries go at the bottom; old entries aren't edited (add a correction entry instead).
Device addresses and logins are in [README.md](README.md#this-station-devices-and-logins).

**Test command:** `.venv/bin/python -m unittest discover -s tests` (stop the app first: the Jetson has
7.5 GB shared CPU / GPU memory). pytest isn't installed in the venv.

## 2026-11-30: station bring-up (in commit `4e1a847`)

### Install, network, cameras
- Installed the branch with `deploy/install.sh --from 9 --yes`; `--check` all OK.
- The Imou / Dahua IPC-F22 cameras have no web page: settings go over ONVIF (`/onvif/device_service`,
  `/onvif/media_service`, WS-UsernameToken digest signed with the **camera's** clock, which starts at
  2000-01-01). A new camera must first be given a password (Imou Life app or Dahua ConfigTool). Before
  that, RTSP answers `403` and the label's safety code is refused. The account locks after about 5 wrong
  passwords, so a password is tested once, never in a loop.
- A new camera falls back to `192.168.1.108` when there is no DHCP (the camera switch has none). The
  second camera was moved to a fixed `.109` with ONVIF `SetNetworkInterfaces`, after pinning `.108` to
  its MAC in the Jetson's ARP table so the request reached the right unit.

### Face scanner (ZKTeco SpeedFace-V3L) over HTTPS
- The scanner always pushed ADMS over **TLS** to port 8088, even with HTTPS off in its menu, so the
  plain-HTTP push server answered `400`. `_PushServer` (app/face_scanner.py) now peeks at the first
  byte of each connection and wraps it in TLS when it is a handshake (`0x16`). It uses a self-signed
  certificate made once with `openssl` in `~/.local/share/UniversalV1/`; the scanner doesn't check it.
  Plain HTTP still works on the same port.
- The scanner also tries port 8098 (`/websocket/videoIntercom`); that is safe to ignore.

### Two stations at boot, one tower per station
- `"stations": 2`; both stations boot into job `D92_QUARTER_GLASS` and start inspecting (last job +
  `auto_start`). `install.sh --check` lists each station's name, boot job and tower.
- **Tower by USB port** (`app/tower_ports.py`): hidapi named towers `/dev/hidrawN`, which changes with
  plug order, so Left / Right could swap after a reboot. `tower_usb_path` now holds the USB port
  (`1-2.1`), resolved at every reconnect. Auto = station n takes the n-th tower by port, skipping towers
  another station picked. A station never falls back to another station's tower.
  Settings > Tower: port list, **Identify** (flashes yellow + beep for 3 s).
- Station labels: the line puts LH glass on the RH table, so Station 1 is labelled **Right** (camera
  `.109`) and Station 2 **Left** (camera `.108`), via `station_name`.

### Monitor on the 10" (1024 × 768) screen
- A job with image tools and no AI model hides "Model: —" and the empty AI table.
- The side panel scrolls (finger drag, `QScroller`) with the OK / NG counters pinned below. Part Check has
  a compact mode under 900 px height, and the Image Tools table is hidden when Part Check shows its only
  tool. Rendered at 1024 × 768 and 1280 × 800, EN / TH: nothing cut. 1024 × 600 still doesn't fit
  (other tabs need ~745 px).
- **No glass = STANDBY, not NG**: the Part Check "no part" result has `extra["absent"]`, which
  `total_state` treats like `pending`. Before, an empty table counted NG and waited for a face scan.

### TensorRT on the Jetson (TensorRT 11.4)
- The system TensorRT is linked into the venv (symlinks to `/usr/lib/python3.12/dist-packages/tensorrt*`).
- TensorRT 11 is strongly typed: FP16 must be in the ONNX. Ultralytics does that with NVIDIA ModelOpt,
  whose pip package brings a second (CPU) `onnxruntime` next to `onnxruntime-gpu`. Instead,
  `tools/export_trt.py` converts the ONNX with `onnxconverter-common` (I/O kept FP32) when ModelOpt is
  missing.
- Measured at 1600 px: seg `.pt` 72 ms vs `.engine` 52 ms; seg1600_ce `.pt` 69 ms vs `.engine` 49 ms.
  Outputs vs `.pt`: detection tensor correlation 1.000, masks 0.9999.
- During an export, Ultralytics tries to `pip install` TensorRT 10 and fails on the read-only symlinks.
  It leaves empty `tensorrt_cu13_*` dist-info folders behind; delete those folders (not with `pip uninstall`).

## 2026-12-01: line I/O, ROI, models (this commit)

### Load and power
- Two 1080p streams at 25 fps + 4 AI checks/s per station: the Jetson hit **over-current throttling**
  (`/sys/class/hwmon/hwmon4/oc3_event_cnt`, about 53 events in 30 s) at 25 W.
- Both cameras set to H.264 1080p **15 fps** over ONVIF (`SetVideoEncoderConfiguration`, GOV 30), and
  the AI rate to **3 checks/s** per station (`slow_tool_hz`). Result: 19 events in 30 s, GPU 28 % → 20 %,
  input power ~12.6 W → ~9.6 W. The rest is probably VS Code on the station and the power supply.

### Vacuum hold, trigger, OK output (relay board `192.168.1.254`)
- New DO role **Vacuum (hold part)** (`vacuum`, `vacuum@2`) in `app/relay_io.py`. It is a level set by
  `set_vacuum()`; `update_state()` (OK / NG) never touches it, and it is re-applied after a reconnect.
- `app/vacuum.py` `VacuumCycle` (pure, explicit time):
  - Grab when a glass is seen 0.5 s.
  - Trigger → good back → release, to turn it over.
  - Front seen → grab → trigger → OK → release.
  - NG → **LOCKED** until an allowed face scan (or Confirm NG).
  - A released glass isn't grabbed again until it has been gone 1 s, or shows its front after a good back.
  - A held glass not seen for 2 s is let go (a false sighting). LOCKED is never let go.
- Monitor: a trigger is ignored while no glass is held. The prompt line shows the step ("Place the glass,
  back side up", "Glass held — press the trigger", "Back OK — turn the glass over"...). Without a trigger
  DI, the settled result drives the vacuum.
- Part Check `side_order` = `back_first` (D92 job): a front before a good back waits ("show the back side
  first") and isn't remembered. `extra["back_done"]` tells the vacuum the back passed.
- Wiring set on Station 1: DI1 / DI2 trigger, DO1 / DO2 OK, DO3 / DO4 vacuum (Station 1 "Right" /
  Station 2 "Left"). The board's outputs all go OFF when the app stops or the link drops, so a locked NG
  glass is released then.
- First live run: the Right station grabbed with an empty fixture, because a glass carried through the
  picture was seen. That led to the 2 s let-go above and to the ROI change below.

### Image tools limited to the ROI; one ROI per station
- Monitor > Set ROI only cropped the YOLO model before. The image tools (Part Check included) searched
  their own area, here the whole frame. Now `Tool.limit` (run-time, not saved) is set by the camera
  worker from the ROI, and `Tool.crop` cuts the tool area to it.
- Both stations run the same job with cameras mounted differently, so the ROI is saved per station:
  `roi` (Station 1), `roi_s2` (Station 2). `AppContext.job_roi` falls back to `roi` until a station has
  its own. `collect_config` keeps the other stations' ROIs when a job is saved.

### Tool dropdowns saved translated text
- In Thai mode a choice combo saved its shown text, so the D92 job had `expected_side: "หลัง"`. Combos now
  save the item data. The job is corrected to `back`.

### D92 models on 49 line-camera photos (`captures/images`, Right camera, new position)
Photos 1–25: glasses with 3 **empty clip seats** (round white caps = no sponge). Photos 26–48: sponges in.
Each photo judged alone with the `.pt`, full frame:

| Model | ms / photo | Empty-seat glass → NG | Good glass → 3/3 |
|---|---|---|---|
| `d92_quarter_glass_seg.pt` | 102 | 25/25 | 16/23 |
| `d92_quarter_glass_seg1600_ce.pt` | 97 | 25/25 (3 empty seats in 23) | 13/23 (two counted 4; #39 read as front) |
| `d92_quarter_glass_det1280_ce.pt` (job's model now) | 67 | 25/25 (3 empty seats in 8) | 15/23 |

- No bad glass would pass. But 7–10 of 23 good glasses would be NG; the yellow sponge at the tip is
  often missed or weak (0.24–0.44).
- **Next:** retrain with line-camera photos from both cameras, then build the `.engine` on the Jetson
  (`tools/export_trt.py`, ~8 min, app stopped).

### Open
- Left station: draw its own ROI.
- Physical tests: solenoids DO3 / DO4, triggers, a full good glass, an NG glass → face scan → release.
- Line-camera photos are kept locally in `D92-Image/D92_pos2/` and on the user's Drive (not in git).

### TensorRT engine for the box model (2026-12-01)
- `d92_quarter_glass_det1280_ce.engine` (FP16, 1280 px, 201 MB, built on this Jetson in 6.5 min):
  model alone 37 ms (`.pt`) vs **28 ms**; the whole Part Check, including reading the photo, 58 ms.
  With both stations busy, each is checked about every 55 ms.
- On the line (two 1080p 15 fps cameras, 3 checks/s per station): **0 over-current events in 30 s** (seg
  engine this morning: 19), GPU 18 %, input power ~8.3 W, memory 4.8 GB used.
- On the 49 line photos: same totals as the `.pt` (glass 49/49, empty-seat glass NG 25/25, good glass
  3/3 in 15/23), but 14 photos differ by one sponge / empty seat. Raw scores on the same input match the `.pt`
  within 0.017 (correlation ≥ 0.99997), so it isn't the FP16 conversion: the engine gets a square
  1280 × 1280 letterbox while the `.pt` pads to a multiple of 32, which tips sponges near the 0.4
  cut-off either way.
- The first build hung 25 min: during the export Ultralytics tries to `pip install tensorrt-cu13` (10.x)
  over the slow link. `tools/export_trt.py` now sets `YOLO_AUTOINSTALL=false`; Ultralytics then
  only warns and builds with the system TensorRT 11. No stray `tensorrt_cu13_*` packages are left
  behind.

## 2026-12-03: check rate, power mode, 1024-wide screen

### Part Check rate (from `0e978e9`)
- Part Check now has its own rate, `part_check_hz` (default 10/s), used when it is the job's only slow tool.
  At 10/s per station (20/s total) the GPU would be busy about 55 % of the time, so it is set to **5/s on both
  stations** (in their settings files, not in git). One station at 5/s: GPU 24 %, 0 over-current events.

### Power loss and power mode
- The Jetson lost power right after a 60 s load test (no shutdown record; `last -x` shows "crash"). After
  the restart, `nvpmodel` read **MAXN_SUPER**, not the 25 W the installer sets (it read 25 W on 11-30 and
  12-01). Set back with `sudo nvpmodel -m 1` (25 W, no restart needed). The supply / cable is still to be
  checked. The cause isn't proven: the journal isn't kept across boots.
- Cameras back to **25 fps** (H.264 1080p, GOV 50): Right `.109` done. Left `.108` was unplugged on
  purpose, so it is still 15 fps until it is set again. One camera at 25 fps, 5/s, 25 W: 0 over-current events
  in 30 s, ~10.3 W. Both cameras at 25 fps are still to be measured.

### UI wider than the 1024 × 768 screen
- `0e978e9` fixed the Settings column at 536 px (was 436). With the section list and the preview (at least 320 px), the
  Settings tab needed 1080 px. A tab widget is as wide as its widest page, so every tab (Monitor too)
  became 1102 px on the 1024 screen.
- Now the column is 436–536 px (stretch 3) and the preview at least 240 × 180 (stretch 2). On a wide screen
  it looks as `0e978e9` intended. Rendered every tab at 1024 × 768, EN and TH: the window needs at most
  1012 × 767, and nothing is cut.

### Tools
- `tools/onvif_camera.py` (standard library): `info`, `video`, `fps N`, `set-ip ADDR` for the Imou / Dahua
  cameras, which have no web page. Requests are signed with the camera's own clock. The password comes from
  `--password` or `CAMERA_PASSWORD`. Try a password once: the account locks after about 5 wrong ones.
- D92 job: Part Check glass `conf` 0.5 → 0.4 (changed on the station in the Tools tab).

### Both cameras at 25 fps; one check rate for both stations (2026-12-03)
- Left camera `.108` (serial F0A6AAHPSF2BF55) back on and set to 25 fps (`tools/onvif_camera.py`).
  Both stations live (25 fps each, 5 checks/s each, box-model engine, 25 W): **0 over-current events
  in 60 s**, GPU 20 % (short peaks to 99 % during a check), ~9.7 W, CPU 43–68 % per core (video
  decoding), 58 °C, 5.3 / 7.5 GB memory.
- A rate changed on one station's Settings page reached only that station's camera: each station had its
  own `part_check_hz` (after a change, Right was at 1/s and Left at 5/s). Now `SHARED_KEYS` (`part_check_hz`,
  `slow_tool_hz`, app/settings.py) are one value for every station, since they share one GPU:
  - `StationsWindow` copies a change to the other stations.
  - A Save also saves it for them (`AppSettings.commit_keys`), without saving their other unsaved edits.
    Revert goes back on all.
  - At start, Station 1's value wins.
  - `AppContext` applies a rate change to its worker however it arrives, and the other page's spinbox
    follows.
- Both stations now run at 1 check/s, the value the user set on the Right page.
- Testing note: a test that leaves a station with unsaved edits hangs the suite at exit (the close
  handler's "save changes?" dialog). Revert in the test's cleanup.
