# Touchless HCI — Hand Gesture Media Control on Jetson Nano

> Control your media player with hand gestures — no keyboard, mouse, or remote needed.

![Python](https://img.shields.io/badge/Python-3.6+-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands-red)
![Platform](https://img.shields.io/badge/Platform-Jetson%20Nano-76B900?logo=nvidia)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## What Is This?

A real-time vision-based gesture recognition system that controls video playback using hand gestures. It runs entirely on-device on the NVIDIA Jetson Nano (no cloud needed), uses a standard USB webcam, and communicates with the mpv media player through a direct IPC socket.

**Highlights:**
- 21 gestures (16 single-hand + 5 two-hand)
- 15–20 FPS real-time on Jetson Nano 4GB
- Sub-100ms end-to-end latency
- Left/Right hand detection with color-coded landmarks
- Palm orientation detection (front vs back)
- 5-layer temporal smoothing eliminates false triggers
- Single Python file — no complex setup

---

## Hardware Requirements

| Component | Specification |
|-----------|---------------|
| Board | NVIDIA Jetson Nano 4GB Developer Kit |
| Camera | USB 2.0 Webcam (640×480 @ 30 FPS) |
| Display | HDMI Monitor |
| Power | 5V 4A barrel jack (recommended) |
| Storage | 32GB+ microSD |

**Total cost: ~$100 USD**

---

## Installation

```bash
# 1. Clone this repository
git clone https://github.com/YOUR_USERNAME/touchless-hci-jetson.git
cd touchless-hci-jetson

# 2. Install system packages
sudo apt-get update
sudo apt-get install -y mpv xdotool zenity python3-pip

# 3. Install Python dependencies
pip3 install -r requirements.txt

# 4. Verify camera works
python3 -c "import cv2; c=cv2.VideoCapture(0); print('OK' if c.read()[0] else 'FAIL'); c.release()"
```

---

## Usage

```bash
# Auto file picker (select any video)
python3 main.py

# Play specific video
python3 main.py --video /path/to/video.mp4

# Play all videos in a folder as playlist
python3 main.py --video-dir /path/to/videos/

# With debug overlay (shows finger states, FPS, latency)
python3 main.py --video /path/to/video.mp4 --debug
```

**Runtime keys:** `q` = quit | `d` = toggle debug | `r` = reset state

---

## Gesture Reference

### Single-Hand (16 gestures)

| Gesture | Fingers | Action |
|---------|---------|--------|
| ✋ Open Palm | All 5 up | Play / Pause |
| ✊ Fist | All curled | Idle (safe) |
| ☝️ Index Point | Index only | Backward 5s |
| ✌️ Peace Sign | Index + Middle | Forward 5s |
| 🤟 Three Up | Idx + Mid + Ring | Volume +5 |
| 🖐 Four Up | All except thumb | Volume −5 |
| 👍 Thumbs Up | Thumb up | Like |
| 👎 Thumbs Down | Thumb down | Quit |
| 🤘 Rock Sign | Index + Pinky | Mute |
| 🤙 Pinky Only | Pinky | Fullscreen |
| 📞 Call Sign | Thumb + Pinky | Next Track |
| 👉 Gun Sign | Thumb + Index | Prev Track |
| 🔫 Three Gun | Thumb + Idx + Mid | Subtitle |
| 🕷️ Spider | Thumb + Idx + Pinky | Audio Track |
| 👋 Palm Wave | 5 + side motion | Wave |

### Two-Hand (5 gestures)

| Gesture | Both Hands Show | Action |
|---------|-----------------|--------|
| 🙌 Both Palms | Open palms | Fullscreen |
| ✊✊ Both Fists | Fists | Quit |
| 3+3 Both Three | 3 fingers each | Volume +10 |
| 4+4 Both Four | 4 fingers each | Volume −10 |
| ✌️✌️ Both Peace | Peace signs | Speed Cycle |

---

## System Architecture

```
┌─────────────┐    ┌──────────────┐    ┌───────────────┐    ┌──────────┐
│ USB Camera  │───▶│  MediaPipe   │───▶│  Classifier   │───▶│ Smoother │
│ (threaded)  │    │  Hands Lite  │    │ (21 patterns) │    │ (5-layer)│
└─────────────┘    └──────────────┘    └───────────────┘    └─────┬────┘
                                                                  │
                   ┌──────────────┐    ┌───────────────┐          │
                   │  HUD Overlay │◀───│  mpv Control  │◀─────────┘
                   │  (OpenCV)    │    │  (IPC Socket)  │
                   └──────────────┘    └───────────────┘
```

**Pipeline stages:**
1. **Threaded Camera** — Captures frames in background thread, main loop never blocks
2. **MediaPipe Hands** — Detects 21 landmarks per hand, lite model for ARM optimization
3. **Gesture Classifier** — Converts landmarks to 5-bit finger patterns, exact match only
4. **5-Layer Smoother** — Debounce → Majority Vote → Confidence EMA → Cooldown → Transition Gate
5. **mpv IPC** — JSON commands over Unix socket, no keyboard simulation needed

---

## Project Structure

```
touchless-hci-jetson/
├── main.py                    # Complete application (single file, ~1500 lines)
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── LICENSE                    # MIT License
├── .gitignore                 # Git ignore rules
├── setup.sh                   # One-command installation script
└── docs/
    ├── Touchless_HCI_Final_Report.docx    # Full project report
    ├── Video_Presentation_Script.docx     # Demo video narration script
    ├── gesture_reference_card.md          # Printable gesture guide
    └── demo_video_guide.md               # How to record the demo
```

---

## Configuration

All parameters are in the config section at the top of `main.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `FINGER_EXT_OFFSET` | 0.06 | Finger extension detection threshold |
| `DEBOUNCE_FRAMES` | 3 | Consecutive frames before gesture accepted |
| `SMOOTHING_WINDOW` | 5 | Majority vote window size |
| `COOLDOWN_SEC` | 1.0 | Seconds between consecutive actions |
| `CONFIDENCE_THRESH` | 0.50 | Minimum confidence to trigger |
| `MP_CONFIDENCE` | 0.7 | MediaPipe detection confidence |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Camera not detected | `--camera-id 1` or check `ls /dev/video*` |
| Low FPS (<10) | Use `--max-hands 1`, improve lighting |
| Gesture shows but doesn't fire | Lower hand between gestures to reset |
| mpv not responding | Check `/tmp/mpvsocket` exists |
| Python 3.6 errors | All code is 3.6 compatible — report if not |

---

## License

MIT License — see [LICENSE](LICENSE)

---

## Acknowledgments

- [Google MediaPipe](https://mediapipe.dev/) — Hand landmark detection
- [NVIDIA Jetson](https://developer.nvidia.com/embedded) — Edge computing platform
- [mpv Player](https://mpv.io/) — Media player with IPC support
