#!/bin/bash
# ═══════════════════════════════════════════════════════
# Touchless HCI — Jetson Nano Setup Script
# Run: chmod +x setup.sh && ./setup.sh
# ═══════════════════════════════════════════════════════

set -e

echo "═══════════════════════════════════════════════"
echo "  Touchless HCI — Installation"
echo "═══════════════════════════════════════════════"

# System packages
echo "[1/4] Installing system packages..."
sudo apt-get update -qq
sudo apt-get install -y -qq mpv xdotool zenity python3-pip ffmpeg

# Python packages
echo "[2/4] Installing Python packages..."
pip3 install mediapipe opencv-python numpy --break-system-packages 2>/dev/null || \
pip3 install mediapipe opencv-python numpy

# Verify camera
echo "[3/4] Testing camera..."
python3 -c "
import cv2
cap = cv2.VideoCapture(0)
ok = cap.read()[0]
cap.release()
print('  Camera: OK' if ok else '  Camera: NOT FOUND — check USB connection')
"

# Verify mpv
echo "[4/4] Testing mpv..."
if command -v mpv &> /dev/null; then
    echo "  mpv: OK ($(mpv --version | head -1))"
else
    echo "  mpv: NOT FOUND"
fi

echo ""
echo "═══════════════════════════════════════════════"
echo "  Setup complete!"
echo ""
echo "  Run the system:"
echo "    python3 main.py --video /path/to/video.mp4"
echo ""
echo "  Or with file picker:"
echo "    python3 main.py"
echo "═══════════════════════════════════════════════"
