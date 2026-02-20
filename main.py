#!/usr/bin/env python3
"""
=============================================================================
Touchless HCI for Media Control Using Hand Gestures — NVIDIA Jetson Nano
=============================================================================

Refined single-file production build based on original TouchlessMediaHCI class.

Gesture Set (12+ gestures):
    Open Palm ........... Play/Pause       Fist ............... Stop
    Swipe Right ......... Forward 10s      Swipe Left ......... Backward 10s
    Pinch Close ......... Volume Up        Pinch Open ......... Volume Down
    OK Sign ............. Mute             Thumbs Up .......... Like (log)
    Two-Hand Spread ..... Fullscreen       Hold Any 2s ........ Toggle Mode
    1-5 Fingers ......... Jump 20%-100%

Pipeline:
    Camera(thread) → MediaPipe → Classifier → Smoother → Mapper → xdotool → VLC

Run:
    python3 main.py                       # defaults
    python3 main.py --debug               # debug overlay
    python3 main.py --max-hands 2         # two-hand gestures
    python3 main.py --benchmark           # write CSV + print report
    python3 main.py --no-display          # headless (no cv2 window)

Keys during runtime:  q = quit  |  d = toggle debug  |  r = reset state

Author : Hackathon Team
Target : Jetson Nano 4GB + USB webcam + VLC
"""

import cv2
import mediapipe as mp
import subprocess
import shutil
import time
import os
import sys
import math
import csv
import signal
import logging
import argparse
import threading
import collections
import statistics
import numpy as np
from enum import Enum, auto
from collections import deque, Counter
from typing import List, Tuple, Optional, Dict


# =============================================================================
#  1. CONFIGURATION — every tunable parameter in one place
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Touchless HCI — Jetson Nano")
    p.add_argument("--camera-id",    type=int,   default=0)
    p.add_argument("--width",        type=int,   default=640)
    p.add_argument("--height",       type=int,   default=480)
    p.add_argument("--fps",          type=int,   default=30)
    p.add_argument("--max-hands",    type=int,   default=2,    choices=[1, 2])
    p.add_argument("--video",        type=str,   default=None,
                   help="Video file to auto-open in mpv")
    p.add_argument("--video-dir",    type=str,   default=None,
                   help="Folder of videos — mpv opens all as playlist")
    p.add_argument("--no-gstreamer", action="store_true")
    p.add_argument("--no-display",   action="store_true",      help="Headless mode")
    p.add_argument("--no-skip",      action="store_true",      help="Disable adaptive frame skip")
    p.add_argument("--debug",        action="store_true",      help="Show debug panel")
    p.add_argument("--use-dbus",     action="store_true",      help="VLC via D-Bus")
    p.add_argument("--benchmark",    action="store_true",      help="CSV + report")
    p.add_argument("--cooldown",     type=float, default=0.7,  help="Seconds between actions")
    p.add_argument("--target-fps",   type=int,   default=20)
    p.add_argument("--log-level",    default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


# ── constant config (mirrors your originals, tuned for real Jetson Nano) ──
CAP_WIDTH, CAP_HEIGHT = 640, 480        # overridden by CLI
MP_CONFIDENCE       = 0.7
MP_TRACK_CONFIDENCE = 0.6
MP_COMPLEXITY       = 0                 # 0 = lite (fast on Nano)
SMOOTHING_WINDOW    = 5                 # majority-vote window (was 7 — too slow)
DEBOUNCE_FRAMES     = 3                 # consecutive identical (was 5 — too slow)
CONFIDENCE_THRESH   = 0.50              # EMA confidence gate (was 0.55)
EMA_ALPHA           = 0.40
COOLDOWN_FRAMES     = 10                # frames after action (was 15)
COOLDOWN_SEC_DEFAULT= 1.0              # seconds between actions (was 1.2)
SWIPE_FRAMES        = 10
SWIPE_MIN_DX        = 0.18              # raised to reduce accidental swipes
SWIPE_MAX_DY        = 0.10
SWIPE_MIN_VEL       = 0.4
PINCH_ENGAGE        = 0.06              # loosened (0.045 was too tight for real hands)
PINCH_RELEASE       = 0.10              # loosened (0.075 gap was too small)
OK_RING_THRESH      = 0.07              # loosened (0.04 was nearly impossible)
HOLD_SECONDS        = 2.0
FINGER_STABLE_N     = 8
TWO_HAND_SPREAD     = 0.30
THUMB_ANGLE_THRESH  = 140.0             # lowered (155 missed many thumbs-up)
FINGER_EXT_OFFSET   = 0.06              # CRITICAL: raised from 0.02 (was causing jitter)


# =============================================================================
#  2. GESTURE ENUM + ACTION MAP
# =============================================================================
#
# 21 gestures total:
#   - 15 single-hand (finger pattern based — proven reliable)
#   - 1  palm orientation (front vs back of hand)
#   - 5  two-hand gestures (both hands detected simultaneously)
#
# Two-hand detection: MediaPipe labels hands as "Left"/"Right".
#   When 2 hands detected, we classify EACH hand independently,
#   then combine results into two-hand gestures.

class G(Enum):
    NONE            = auto()
    # ── Single-hand: finger patterns ──
    OPEN_PALM       = auto()   # T I M R P   → Play/Pause
    FIST            = auto()   # - - - - -   → Idle (safe)
    INDEX_ONLY      = auto()   # - I - - -   → Backward 5s
    PEACE_SIGN      = auto()   # - I M - -   → Forward 5s
    THREE_UP        = auto()   # - I M R -   → Vol Up
    FOUR_UP         = auto()   # - I M R P   → Vol Down
    THUMBS_UP       = auto()   # T(up) only  → Like
    THUMBS_DOWN     = auto()   # T(down)     → Stop/Quit
    ROCK_SIGN       = auto()   # - I - - P   → Mute
    PINKY_ONLY      = auto()   # - - - - P   → Fullscreen
    CALL_SIGN       = auto()   # T - - - P   → Next Track
    GUN_SIGN        = auto()   # T I - - -   → Prev Track
    THREE_GUN       = auto()   # T I M - -   → Subtitle
    SPIDER_SIGN     = auto()   # T I - - P   → Audio Track
    PALM_WAVE       = auto()   # 5 + motion  → Wave (no action)
    # ── Palm orientation ──
    PALM_BACK       = auto()   # Back of hand → Brightness down
    # ── Two-hand gestures ──
    TWO_PALM        = auto()   # Both open   → Fullscreen toggle
    TWO_FIST        = auto()   # Both fist   → Quit mpv
    TWO_VOL_UP      = auto()   # Both 3-up   → Vol +10
    TWO_VOL_DOWN    = auto()   # Both 4-up   → Vol -10
    TWO_PEACE       = auto()   # Both peace  → Speed toggle


MPV_SOCKET = "/tmp/mpvsocket"

# gesture → (mpv_ipc_cmd, xdotool_key, HUD_label)
ACTION_MAP = {
    G.OPEN_PALM:    ('cycle pause',         "space",    "PLAY / PAUSE"),
    G.FIST:         ('',                    "",         "IDLE"),
    G.PEACE_SIGN:   ('seek 5',              "Right",    "FWD 5s"),
    G.INDEX_ONLY:   ('seek -5',             "Left",     "BWD 5s"),
    G.THREE_UP:     ('add volume 5',        "0",        "VOL +5"),
    G.FOUR_UP:      ('add volume -5',       "9",        "VOL -5"),
    G.THUMBS_UP:    ('',                    "",         "LIKED"),
    G.THUMBS_DOWN:  ('quit',                "q",        "QUIT"),
    G.ROCK_SIGN:    ('cycle mute',          "m",        "MUTE"),
    G.PINKY_ONLY:   ('cycle fullscreen',    "f",        "FULLSCREEN"),
    G.CALL_SIGN:    ('playlist-next',       "greater",  "NEXT"),
    G.GUN_SIGN:     ('playlist-prev',       "less",     "PREV"),
    G.THREE_GUN:    ('cycle sub',           "v",        "SUBTITLE"),
    G.SPIDER_SIGN:  ('cycle audio',         "numbersign","AUDIO TRK"),
    G.PALM_WAVE:    ('',                    "",         "WAVE"),
    G.PALM_BACK:    ('add brightness -1',   "3",        "BRIGHT -"),
    G.TWO_PALM:     ('cycle fullscreen',    "f",        "FULLSCREEN"),
    G.TWO_FIST:     ('quit',                "q",        "QUIT"),
    G.TWO_VOL_UP:   ('add volume 10',       "0",        "VOL +10"),
    G.TWO_VOL_DOWN: ('add volume -10',      "9",        "VOL -10"),
    G.TWO_PEACE:    ('cycle-values speed 1.0 1.5 2.0 0.5', "", "SPEED"),
}

GESTURE_LABELS = {g: v[2] for g, v in ACTION_MAP.items()}
GESTURE_LABELS[G.NONE] = ""


# =============================================================================
#  3. THREADED CAMERA — keeps capture buffer fresh, main thread never blocks
# =============================================================================

class ThreadedCamera:
    """
    Replaces your bare cv2.VideoCapture with a dedicated capture thread.
    Main loop always gets the *latest* frame (no queue, no stale frames).
    Supports GStreamer pipeline for Jetson Nano hardware decode.
    """

    def __init__(self, device=0, w=640, h=480, fps=30, use_gst=True):
        self.device = device
        self.w, self.h, self.fps_target = w, h, fps
        self.use_gst = use_gst
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._capture_fps = 0.0
        self._last_t = 0.0

    # ── GStreamer pipelines for USB cam on Jetson ──
    def _gst_pipelines(self) -> list:
        """Return list of GStreamer pipelines to try in order."""
        return [
            # Pipeline 1: Raw format (most compatible with USB cams)
            (f"v4l2src device=/dev/video{self.device} ! "
             f"video/x-raw, width={self.w}, height={self.h}, framerate={self.fps_target}/1 ! "
             f"videoconvert ! video/x-raw, format=BGR ! appsink drop=1"),
            # Pipeline 2: MJPEG decode
            (f"v4l2src device=/dev/video{self.device} ! "
             f"image/jpeg, width={self.w}, height={self.h}, framerate={self.fps_target}/1 ! "
             f"jpegdec ! videoconvert ! video/x-raw, format=BGR ! appsink drop=1"),
        ]

    def start(self) -> bool:
        # Try GStreamer pipelines in order
        if self.use_gst:
            for i, pipe in enumerate(self._gst_pipelines()):
                logging.info(f"GStreamer pipeline {i+1}: {pipe}")
                cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
                if cap.isOpened():
                    # Test-read one frame to verify it actually works
                    ok, test = cap.read()
                    if ok and test is not None:
                        self._cap = cap
                        logging.info(f"GStreamer pipeline {i+1} OK")
                        break
                    else:
                        cap.release()
                        logging.warning(f"GStreamer pipeline {i+1} opened but no frames")
                else:
                    logging.warning(f"GStreamer pipeline {i+1} failed to open")

        # Fallback to V4L2 (your original method)
        if self._cap is None:
            logging.info("Using V4L2 fallback (no GStreamer)")
            self._cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            if not self._cap.isOpened():
                # Last resort: default backend
                self._cap = cv2.VideoCapture(self.device)
            if self._cap.isOpened():
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.w)
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
                self._cap.set(cv2.CAP_PROP_FPS,          self.fps_target)
                self._cap.set(cv2.CAP_PROP_FOURCC,
                              cv2.VideoWriter_fourcc(*'MJPG'))

        if not self._cap or not self._cap.isOpened():
            logging.error("Cannot open camera")
            return False

        # Buffer size = 1 to minimize latency (some cams don't support this)
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        # Verify we can actually read frames
        ok, test_frame = self._cap.read()
        if not ok or test_frame is None:
            logging.error("Camera opened but cannot read frames")
            return False
        self._frame = test_frame  # use as first frame immediately

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        gst_str = "gst=ON" if self.use_gst and "gst" not in str(type(self._cap)) else "gst=OFF"
        logging.info(f"Camera ready: {actual_w}x{actual_h} {gst_str}")
        return True

    def _loop(self):
        fails = 0
        while self._running:
            ok, frame = self._cap.read()
            now = time.time()
            if not ok or frame is None:
                fails += 1
                if fails > 30:
                    logging.error("Camera: 30 consecutive failures")
                    self._running = False
                continue
            fails = 0
            if self._last_t > 0:
                dt = now - self._last_t
                if dt > 0:
                    self._capture_fps = 0.9 * self._capture_fps + 0.1 / dt
            self._last_t = now
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    def read(self):
        """Returns (ok, frame_copy, frame_id)."""
        with self._lock:
            if self._frame is None:
                return False, None, 0
            return True, self._frame.copy(), self._frame_id

    @property
    def running(self): return self._running
    @property
    def cap_fps(self): return self._capture_fps

    def stop(self):
        self._running = False
        if self._thread: self._thread.join(timeout=2)
        if self._cap:    self._cap.release()
        logging.info("Camera stopped")


# =============================================================================
#  4. GESTURE CLASSIFIER — full landmark geometry (replaces your get_gesture)
# =============================================================================

class GestureClassifier:
    """
    Gesture classifier with:
      - Finger pattern matching (proven reliable on Jetson Nano)
      - Palm orientation detection (front vs back of hand)
      - Left/Right hand awareness (MediaPipe handedness label)
      - Two-hand gesture combining
      - Fuzzy matching (tolerates 1 finger flicker)
      - Temporal stability buffer
    """

    WRIST = 0
    THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
    INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
    MID_MCP,   MID_PIP,   MID_DIP,   MID_TIP   = 9, 10, 11, 12
    RING_MCP,  RING_PIP,  RING_DIP,  RING_TIP  = 13, 14, 15, 16
    PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

    PATTERN_MAP = {
        (True,  True,  True,  True,  True):  G.OPEN_PALM,
        (False, False, False, False, False): G.FIST,
        (False, True,  False, False, False): G.INDEX_ONLY,
        (False, True,  True,  False, False): G.PEACE_SIGN,
        (False, True,  True,  True,  False): G.THREE_UP,
        (False, True,  True,  True,  True):  G.FOUR_UP,
        (False, True,  False, False, True):  G.ROCK_SIGN,
        (False, False, False, False, True):  G.PINKY_ONLY,
        (True,  False, False, False, True):  G.CALL_SIGN,
        (True,  True,  False, False, False): G.GUN_SIGN,
        (True,  True,  True,  False, False): G.THREE_GUN,
        (True,  True,  False, False, True):  G.SPIDER_SIGN,
    }

    CONF_MAP = {
        G.OPEN_PALM: 0.92, G.FIST: 0.90, G.INDEX_ONLY: 0.85,
        G.PEACE_SIGN: 0.87, G.THREE_UP: 0.84, G.FOUR_UP: 0.83,
        G.THUMBS_UP: 0.86, G.THUMBS_DOWN: 0.84, G.ROCK_SIGN: 0.88,
        G.PINKY_ONLY: 0.86, G.CALL_SIGN: 0.87, G.GUN_SIGN: 0.86,
        G.THREE_GUN: 0.84, G.SPIDER_SIGN: 0.85, G.PALM_WAVE: 0.80,
        G.PALM_BACK: 0.82, G.TWO_PALM: 0.90, G.TWO_FIST: 0.88,
        G.TWO_VOL_UP: 0.86, G.TWO_VOL_DOWN: 0.85, G.TWO_PEACE: 0.87,
    }

    # Two-hand gesture combinations: (left_gesture, right_gesture) → combined
    TWO_HAND_MAP = {
        (G.OPEN_PALM, G.OPEN_PALM): G.TWO_PALM,
        (G.FIST,      G.FIST):      G.TWO_FIST,
        (G.THREE_UP,  G.THREE_UP):  G.TWO_VOL_UP,
        (G.FOUR_UP,   G.FOUR_UP):   G.TWO_VOL_DOWN,
        (G.PEACE_SIGN,G.PEACE_SIGN):G.TWO_PEACE,
    }

    def __init__(self):
        self._wrist_hist  = deque(maxlen=SWIPE_FRAMES)
        self._time_hist   = deque(maxlen=SWIPE_FRAMES)
        # Stability: buffer last N classifications
        self._stable_buf  = deque(maxlen=5)
        # Hand info for overlay
        self.last_hand_info = ""  # "Left" / "Right" / "Both"
        self.last_palm_facing = ""  # "Front" / "Back"

    def classify(self, hands_data, timestamp):
        """
        Args:
            hands_data: list of (landmarks, handedness_label) tuples
        Returns:
            (gesture, confidence, debug_info)
        """
        if not hands_data:
            self._wrist_hist.clear()
            self._time_hist.clear()
            self._stable_buf.clear()
            self.last_hand_info = ""
            self.last_palm_facing = ""
            return G.NONE, 0.0, ""

        # ════════════════════════════════════
        # TWO-HAND DETECTION
        # Requires: 2 hands detected + physically separated + different labels
        # ════════════════════════════════════
        if len(hands_data) >= 2:
            lm1, label1 = hands_data[0]
            lm2, label2 = hands_data[1]

            # GUARD 1: Must have DIFFERENT handedness labels
            # MediaPipe sometimes detects same hand twice with same label
            if label1 != label2:
                # GUARD 2: Wrists must be physically far apart
                # Prevents same hand detected twice at slightly different positions
                wrist_dist = math.sqrt(
                    (lm1[self.WRIST].x - lm2[self.WRIST].x)**2 +
                    (lm1[self.WRIST].y - lm2[self.WRIST].y)**2)

                if wrist_dist > 0.20:  # at least 20% of frame apart
                    g1 = self._classify_single(lm1)
                    g2 = self._classify_single(lm2)

                    # GUARD 3: Both hands must be a recognized gesture (not NONE)
                    if g1 != G.NONE and g2 != G.NONE:
                        combo = self.TWO_HAND_MAP.get((g1, g2))
                        if combo is None:
                            combo = self.TWO_HAND_MAP.get((g2, g1))
                        if combo is not None:
                            self.last_hand_info = "BOTH"
                            conf = self.CONF_MAP.get(combo, 0.85)
                            return combo, conf, "2H:" + combo.name

            # If two-hand combo didn't match, use the FIRST hand only
            self.last_hand_info = label1

        # ════════════════════════════════════
        # SINGLE HAND
        # ════════════════════════════════════
        lm, hand_label = hands_data[0]
        self.last_hand_info = hand_label

        # Wrist tracking
        wx, wy = lm[self.WRIST].x, lm[self.WRIST].y
        self._wrist_hist.append((wx, wy))
        self._time_hist.append(timestamp)

        fingers = self._finger_states(lm)
        pattern = tuple(fingers)

        dbg = "T:{} I:{} M:{} R:{} P:{}".format(
            *[int(f) for f in fingers])

        # ── Palm orientation: detect for display only ──
        # (Not used to trigger actions — too unreliable, clashes with OPEN_PALM)
        palm_facing = self._detect_palm_facing(lm)
        self.last_palm_facing = palm_facing

        # Thumb only → up or down
        if pattern == (True, False, False, False, False):
            if lm[self.THUMB_TIP].y < lm[self.THUMB_MCP].y - 0.03:
                return G.THUMBS_UP, 0.86, dbg + " ThumbUp"
            elif lm[self.THUMB_TIP].y > lm[self.THUMB_MCP].y + 0.03:
                return G.THUMBS_DOWN, 0.84, dbg + " ThumbDn"
            return G.THUMBS_UP, 0.75, dbg + " ThumbSide"

        # Wave (5 fingers + lateral motion)
        if sum(fingers) == 5 and all(fingers):
            if self._check_wave():
                self._wrist_hist.clear()
                return G.PALM_WAVE, 0.80, dbg + " Wave"

        # Pattern lookup
        gesture = self.PATTERN_MAP.get(pattern)
        if gesture is not None:
            conf = self.CONF_MAP.get(gesture, 0.80)
            # Stability: must see same gesture 2 times in a row
            self._stable_buf.append(gesture)
            if len(self._stable_buf) >= 2:
                if self._stable_buf[-1] == self._stable_buf[-2]:
                    return gesture, conf, dbg
            # Not stable yet — don't return it
            return G.NONE, 0.0, dbg + " ~wait"

        # No fuzzy match — exact patterns only for reliability
        # Fuzzy matching (4/5 finger match) caused too many false triggers
        return G.NONE, 0.0, dbg

    def _classify_single(self, lm):
        """Classify a single hand into a basic gesture (for two-hand use)."""
        fingers = self._finger_states(lm)
        pattern = tuple(fingers)
        if pattern == (True, False, False, False, False):
            return G.THUMBS_UP
        g = self.PATTERN_MAP.get(pattern)
        if g is not None:
            return g
        return G.NONE

    def _detect_palm_facing(self, lm):
        """Detect if palm faces camera (Front) or away (Back).
        
        Method: Compare the cross product of (wrist→index_mcp) x (wrist→pinky_mcp).
        If z-component > 0 for right hand → palm faces camera.
        We use the x-coordinates: if index_mcp.x < pinky_mcp.x → front (right hand).
        """
        idx_mcp = lm[self.INDEX_MCP]
        pnk_mcp = lm[self.PINKY_MCP]
        wrist   = lm[self.WRIST]
        # Vector from wrist to index and wrist to pinky
        vi = (idx_mcp.x - wrist.x, idx_mcp.y - wrist.y)
        vp = (pnk_mcp.x - wrist.x, pnk_mcp.y - wrist.y)
        # 2D cross product (z-component)
        cross_z = vi[0] * vp[1] - vi[1] * vp[0]
        # Positive = palm facing camera (for mirrored/flipped image)
        return "Front" if cross_z > 0 else "Back"

    def reset(self):
        self._wrist_hist.clear()
        self._time_hist.clear()
        self._stable_buf.clear()

    def _finger_states(self, lm):
        states = []
        a = self._angle3(lm[self.THUMB_CMC], lm[self.THUMB_MCP], lm[self.THUMB_TIP])
        states.append(a > THUMB_ANGLE_THRESH)
        for tip, pip_ in [
            (self.INDEX_TIP, self.INDEX_PIP), (self.MID_TIP, self.MID_PIP),
            (self.RING_TIP, self.RING_PIP), (self.PINKY_TIP, self.PINKY_PIP),
        ]:
            d_tip = self._dist2(lm[tip], lm[self.WRIST])
            d_pip = self._dist2(lm[pip_], lm[self.WRIST])
            states.append(d_tip > d_pip + FINGER_EXT_OFFSET)
        return states

    def _check_wave(self):
        if len(self._wrist_hist) < SWIPE_FRAMES:
            return False
        pos = list(self._wrist_hist)
        ts  = list(self._time_hist)
        dt  = ts[-1] - ts[0]
        if dt <= 0: return False
        dx = abs(pos[-1][0] - pos[0][0])
        dy = abs(pos[-1][1] - pos[0][1])
        return dx > 0.20 and dy < 0.10 and dx / dt > 0.5

    @staticmethod
    def _dist2(a, b):
        return math.sqrt((a.x - b.x)**2 + (a.y - b.y)**2)

    @staticmethod
    def _angle3(a, b, c):
        ba = (a.x - b.x, a.y - b.y)
        bc = (c.x - b.x, c.y - b.y)
        dot = ba[0]*bc[0] + ba[1]*bc[1]
        m1  = math.sqrt(ba[0]**2 + ba[1]**2)
        m2  = math.sqrt(bc[0]**2 + bc[1]**2)
        if m1 * m2 == 0: return 0.0
        return math.degrees(math.acos(max(-1.0, min(1.0, dot / (m1 * m2)))))


# =============================================================================
#  5. GESTURE SMOOTHER — 5-layer temporal filter
# =============================================================================

class GestureSmoother:
    """
    Pipeline: Raw → Debounce → Majority Vote → Confidence EMA → Cooldown → Output

    Layer           | Eliminates
    ────────────────┼──────────────────────
    Debounce        | Single-frame noise
    Majority vote   | Classification jitter
    Confidence EMA  | Low-confidence flickers
    Cooldown        | Accidental repeat triggers
    Transition gate | Impossible state jumps
    """

    def __init__(self, cooldown_sec=0.7):
        self.cooldown_sec    = cooldown_sec
        # debounce
        self._db_count       = 0
        self._db_gesture     = G.NONE
        # majority vote
        self._vote_buf: deque = deque(maxlen=SMOOTHING_WINDOW)
        # EMA
        self._ema_conf       = 0.0
        # cooldown
        self._last_action_t: Dict[G, float] = {}
        self._global_cd_until = 0.0
        self._frames_since    = 0
        # output
        self._last_out        = G.NONE
        # stats
        self.total_raw        = 0
        self.total_out        = 0

    def process(self, gesture: G, confidence: float, ts: float) -> Tuple[G, float]:
        """
        Returns (smoothed_gesture, smoothed_confidence).
        G.NONE means suppress.
        """
        self.total_raw += 1

        # ── CRITICAL: Reset when no hand or fist ──
        # Allows same gesture to fire again after you lower your hand
        if gesture == G.NONE or gesture == G.FIST:
            self._db_count = 0
            self._db_gesture = G.NONE
            self._last_out = G.NONE   # KEY FIX: unlocks re-trigger
            self._ema_conf *= 0.8
            self._frames_since += 1
            return G.NONE, 0.0

        # ── Layer 1: Debounce ──
        if gesture == self._db_gesture:
            self._db_count += 1
        else:
            self._db_gesture = gesture; self._db_count = 1
        if self._db_count < DEBOUNCE_FRAMES:
            self._frames_since += 1
            return G.NONE, 0.0

        # ── Layer 2: Majority vote ──
        self._vote_buf.append(gesture)
        if len(self._vote_buf) < 3:
            return G.NONE, 0.0
        counts  = Counter(self._vote_buf)
        winner, wcount = counts.most_common(1)[0]
        ratio   = wcount / len(self._vote_buf)
        if ratio < 0.5:
            self._frames_since += 1
            return G.NONE, 0.0

        # ── Layer 3: Confidence EMA ──
        if winner == G.NONE:
            self._ema_conf *= (1 - EMA_ALPHA)
        else:
            self._ema_conf = EMA_ALPHA * confidence + (1 - EMA_ALPHA) * self._ema_conf
        if self._ema_conf < CONFIDENCE_THRESH:
            self._frames_since += 1
            return G.NONE, self._ema_conf

        # ── Layer 4: Cooldown ──
        if ts < self._global_cd_until or self._frames_since < COOLDOWN_FRAMES:
            self._frames_since += 1
            return G.NONE, self._ema_conf
        last = self._last_action_t.get(winner, 0.0)
        if ts - last < self.cooldown_sec:
            return G.NONE, self._ema_conf

        if winner == G.NONE:
            self._last_out = G.NONE
            return G.NONE, 0.0

        # ── Layer 5: Transition gate (sustained gestures trigger once) ──
        transient = winner in (G.PALM_WAVE, G.TWO_FIST)  # transient gestures
        if not transient and winner == self._last_out:
            return G.NONE, self._ema_conf

        # ── Accept ──
        self._last_out             = winner
        self._last_action_t[winner] = ts
        self._global_cd_until       = ts + self.cooldown_sec
        self._frames_since          = 0
        self.total_out             += 1
        if transient:
            self._vote_buf.clear()

        return winner, self._ema_conf

    def reset(self):
        self._db_count = 0; self._db_gesture = G.NONE
        self._vote_buf.clear(); self._ema_conf = 0.0
        self._last_action_t.clear(); self._global_cd_until = 0.0
        self._last_out = G.NONE; self._frames_since = 0


# =============================================================================
#  6. SYSTEM CONTROLLER — xdotool → D-Bus → pynput fallback chain
# =============================================================================

class SystemController:
    """
    Controls mpv via IPC socket (most reliable) with xdotool fallback.

    mpv MUST be started with:
        mpv --input-ipc-server=/tmp/mpvsocket /path/to/video.mp4
    """

    def __init__(self, use_dbus=False):
        self.use_dbus      = use_dbus
        self._has_xdotool  = shutil.which("xdotool") is not None
        self.history: list  = []

        if os.path.exists(MPV_SOCKET):
            logging.info(f"mpv IPC socket found: {MPV_SOCKET}")
        else:
            logging.warning(f"mpv IPC socket NOT found at {MPV_SOCKET}")
            logging.warning(f"  Start mpv with: mpv --input-ipc-server={MPV_SOCKET} video.mp4")

    def execute(self, gesture: G) -> bool:
        """Execute the action for a gesture. Returns True on success."""
        entry = ACTION_MAP.get(gesture)
        if not entry:
            return False
        ipc_cmd, key_fallback, label = entry

        # No-op gestures
        if not ipc_cmd and not key_fallback:
            self.history.append((time.time(), label, "log"))
            logging.info(f"ACTION: {label} [logged]")
            return True

        # ── Method 1: mpv IPC socket (BEST — 100% reliable) ──
        if ipc_cmd and self._exec_ipc(ipc_cmd):
            self.history.append((time.time(), label, "ipc"))
            logging.info(f"ACTION: {label} [ipc: {ipc_cmd}]")
            return True

        # ── Method 2: xdotool (fallback) ──
        if key_fallback and self._has_xdotool:
            try:
                subprocess.Popen(["xdotool", "key", key_fallback],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.history.append((time.time(), label, "xdotool"))
                logging.info(f"ACTION: {label} [{key_fallback}] → xdotool")
                return True
            except Exception:
                pass

        logging.warning(f"Failed to execute: {label}")
        return False

    def _exec_ipc(self, cmd: str) -> bool:
        """Send command to mpv via JSON IPC over Unix socket."""
        import socket as sock_mod
        import json

        if not os.path.exists(MPV_SOCKET):
            return False
        try:
            s = sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_STREAM)
            s.settimeout(0.3)
            s.connect(MPV_SOCKET)
            parts = cmd.split()
            payload = json.dumps({"command": parts}) + "\n"
            s.sendall(payload.encode())
            try:
                s.recv(256)   # read response (confirms success)
            except sock_mod.timeout:
                pass
            s.close()
            return True
        except Exception as e:
            logging.debug(f"IPC failed: {e}")
            return False

    @staticmethod
    def launch_player(video_path=None, video_dir=None):
        """
        Auto-launch mpv with IPC socket enabled.
        
        Priority:
          1. --video /path/to/file.mp4  (play specific file)
          2. --video-dir /path/to/folder (play all videos in folder)
          3. No args → open file picker dialog (zenity)
          4. If zenity not available → just remind user
        """
        # Check if mpv already running with our socket
        if os.path.exists(MPV_SOCKET):
            try:
                subprocess.check_output(["pidof", "mpv"])
                logging.info("mpv already running with IPC socket")
                return True
            except subprocess.CalledProcessError:
                # Socket file exists but mpv not running — clean up stale socket
                try: os.remove(MPV_SOCKET)
                except: pass

        # Build the mpv command
        mpv_base = ["mpv", f"--input-ipc-server={MPV_SOCKET}",
                    "--keep-open=yes",       # don't close when video ends
                    "--osd-level=1"]         # show OSD for volume/seek feedback

        target = None

        # Option 1: specific video file
        if video_path:
            if os.path.isfile(video_path):
                target = [video_path]
                logging.info(f"Opening video: {video_path}")
            else:
                logging.error(f"Video file not found: {video_path}")
                return False

        # Option 2: folder of videos
        elif video_dir:
            if os.path.isdir(video_dir):
                # Find all video files in the folder
                video_exts = ('.mp4', '.mkv', '.avi', '.mov', '.webm', '.flv',
                              '.wmv', '.m4v', '.mpg', '.mpeg', '.3gp')
                files = sorted([
                    os.path.join(video_dir, f) for f in os.listdir(video_dir)
                    if f.lower().endswith(video_exts)
                ])
                if files:
                    target = files
                    logging.info(f"Opening {len(files)} videos from: {video_dir}")
                else:
                    logging.error(f"No video files found in: {video_dir}")
                    return False
            else:
                logging.error(f"Directory not found: {video_dir}")
                return False

        # Option 3: file picker dialog
        else:
            if shutil.which("zenity"):
                logging.info("Opening file picker...")
                try:
                    result = subprocess.run(
                        ["zenity", "--file-selection",
                         "--title=Select Video for Gesture Control",
                         "--file-filter=Video files|*.mp4 *.mkv *.avi *.mov *.webm *.flv",
                         "--file-filter=All files|*"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        timeout=60)
                    selected = result.stdout.decode(errors='replace').strip()
                    if result.returncode == 0 and selected:
                        if os.path.isfile(selected):
                            target = [selected]
                            logging.info(f"Selected: {selected}")
                        else:
                            logging.error(f"Selected file not found: {selected}")
                            return False
                    else:
                        logging.info("No file selected")
                        logging.info(f"  Run with: python3 main.py --video /path/to/video.mp4")
                        return False
                except subprocess.TimeoutExpired:
                    logging.info("File picker timed out")
                    return False
                except Exception as e:
                    logging.error(f"File picker error: {e}")
                    return False
            else:
                logging.info("No video specified and zenity not installed.")
                logging.info("Start mpv manually in another terminal:")
                logging.info(f"  mpv --input-ipc-server={MPV_SOCKET} /path/to/video.mp4")
                logging.info("Or run with: python3 main.py --video /path/to/video.mp4")
                return False

        # Launch mpv in background
        cmd = mpv_base + target
        logging.info(f"Launching mpv: {' '.join(cmd)}")
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            # Give mpv a moment to start or fail
            time.sleep(1.0)
            # Check if it crashed immediately
            ret = proc.poll()
            if ret is not None:
                err = proc.stderr.read().decode(errors='replace') if proc.stderr else ""
                logging.error(f"mpv exited immediately with code {ret}")
                if err:
                    logging.error(f"mpv error: {err[:500]}")
                return False
        except FileNotFoundError:
            logging.error("mpv not found! Install with: sudo apt-get install mpv")
            return False
        except Exception as e:
            logging.error(f"Failed to launch mpv: {e}")
            return False

        # Wait for IPC socket to appear (up to 8 seconds)
        logging.info("Waiting for mpv IPC socket...")
        for i in range(80):
            if os.path.exists(MPV_SOCKET):
                logging.info("mpv IPC socket ready!")
                time.sleep(0.5)  # extra settle time
                return True
            time.sleep(0.1)

        logging.warning("mpv started but IPC socket not ready — try manually:")
        logging.warning(f"  mpv --input-ipc-server={MPV_SOCKET} {target[0]}")
        return True


# =============================================================================
#  7. PERFORMANCE MONITOR — FPS + latency + CSV benchmark
# =============================================================================

class PerfMonitor:
    """Tracks FPS, per-stage latency, and optionally writes CSV for graphs."""

    def __init__(self, target_fps=20, enable_csv=False):
        self.target_fps  = target_fps
        self._ftimes: deque = deque(maxlen=60)
        self._fps_ema    = 0.0
        self._lat_hist:  deque = deque(maxlen=300)
        self._frame_start = 0.0
        self._stage_start = 0.0
        self._stages: Dict[str, float] = {}
        self._total       = 0
        self._skipped     = 0
        self._consec_skips = 0  # consecutive skip counter (prevents death spiral)
        self._start       = time.time()
        # CSV
        self._csv_f = None; self._csv_w = None
        if enable_csv:
            self._csv_f = open("performance_log.csv", "w", newline="")
            self._csv_w = csv.writer(self._csv_f)
            self._csv_w.writerow(["timestamp", "frame_id", "total_ms",
                                  "inference_ms", "classify_ms", "fps",
                                  "gesture", "skipped"])

    def begin(self, fid: int):
        self._frame_start = time.perf_counter()
        self._total       = fid
        self._stages.clear()

    def stage_start(self):
        self._stage_start = time.perf_counter()

    def stage_end(self, name: str):
        self._stages[name] = (time.perf_counter() - self._stage_start) * 1000

    @property
    def inference_ms(self): return self._stages.get("inference", 0)
    @property
    def classify_ms(self): return self._stages.get("classify", 0)

    def should_skip(self, enable=True) -> bool:
        """Adaptive frame skip when behind target.
        
        Safeguards against death-spiral:
          - Never skip during warmup (first 60 frames)
          - Max 2 consecutive skips then force-process
          - Only skip when FPS is actually measured and dropping
        """
        if not enable:
            self._consec_skips = 0
            return False
        # Warmup: never skip first 60 frames so EMA can stabilise
        if self._total < 60:
            self._consec_skips = 0
            return False
        # Never skip more than 2 in a row (prevents freeze)
        if self._consec_skips >= 2:
            self._consec_skips = 0
            return False
        # Only skip if we have a valid FPS reading AND it's below threshold
        if self._fps_ema > 1.0 and self._fps_ema < self.target_fps * 0.6:
            self._skipped += 1
            self._consec_skips += 1
            return True
        self._consec_skips = 0
        return False

    def end(self, gesture_name=""):
        now = time.perf_counter()
        total_ms = (now - self._frame_start) * 1000
        self._lat_hist.append(total_ms)
        self._ftimes.append(now)
        if len(self._ftimes) >= 2:
            dt = self._ftimes[-1] - self._ftimes[0]
            if dt > 0:
                ifps = (len(self._ftimes) - 1) / dt
                self._fps_ema = 0.1 * ifps + 0.9 * self._fps_ema

        if self._csv_w:
            self._csv_w.writerow([
                f"{now:.3f}", self._total, f"{total_ms:.1f}",
                f"{self.inference_ms:.1f}", f"{self.classify_ms:.1f}",
                f"{self._fps_ema:.1f}", gesture_name,
                0,
            ])

    @property
    def fps(self): return self._fps_ema
    @property
    def latency_ms(self):
        return self._lat_hist[-1] if self._lat_hist else 0

    def report(self):
        lats = list(self._lat_hist)
        if not lats: lats = [0]
        sl = sorted(lats); n = len(sl)
        runtime = time.time() - self._start
        print("\n" + "=" * 60)
        print("  PERFORMANCE REPORT")
        print("=" * 60)
        print(f"  Runtime:      {runtime:.1f}s")
        print(f"  Frames:       {self._total}")
        print(f"  Skipped:      {self._skipped}")
        print(f"  Avg FPS:      {self._fps_ema:.1f}")
        print(f"  Latency mean: {statistics.mean(lats):.1f}ms")
        print(f"  Latency p50:  {sl[n//2]:.1f}ms")
        print(f"  Latency p95:  {sl[int(n*0.95)]:.1f}ms")
        print(f"  Latency p99:  {sl[int(n*0.99)]:.1f}ms")
        fps_ok = "PASS" if self._fps_ema >= 15 else "FAIL"
        lat_ok = "PASS" if sl[int(n*0.95)] < 200 else "FAIL"
        print(f"  FPS ≥15:      {fps_ok}")
        print(f"  P95 <200ms:   {lat_ok}")
        print("=" * 60 + "\n")

    def close(self):
        self.report()
        if self._csv_f: self._csv_f.close(); logging.info("CSV → performance_log.csv")


# =============================================================================
#  8. DISPLAY OVERLAY — FPS, gesture, confidence bar, debug panel
# =============================================================================

class Overlay:
    """Professional HUD overlay for the gesture control window."""

    # Modern color palette (BGR)
    BG_DARK   = (20, 20, 20)
    BG_PANEL  = (35, 35, 40)
    ACCENT    = (230, 160, 50)    # warm orange-gold
    GREEN     = (80, 220, 120)
    CYAN      = (220, 200, 60)
    WHITE     = (240, 240, 240)
    YELLOW    = (60, 220, 255)
    RED       = (60, 60, 240)
    GREY      = (160, 160, 160)
    DIM       = (100, 100, 100)
    BLUE_GLOW = (255, 180, 60)

    FONT      = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SM   = cv2.FONT_HERSHEY_PLAIN

    def __init__(self):
        self._action_text  = ""
        self._action_until = 0.0
        self._action_hist  = deque(maxlen=4)  # last 4 actions for history bar
        self._gesture_hold_start = 0.0
        self._gesture_hold_name  = G.NONE

    def _rounded_rect(self, frame, x1, y1, x2, y2, color, alpha=0.7):
        """Draw a semi-transparent rectangle."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    def _bar(self, frame, x, y, w, h, value, color, bg=(60, 60, 60)):
        """Draw a progress bar with value 0.0-1.0."""
        cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)
        fill = int(w * max(0.0, min(1.0, value)))
        if fill > 0:
            cv2.rectangle(frame, (x, y), (x + fill, y + h), color, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 80, 80), 1)

    def draw(self, frame, *, gesture, raw_gesture=None, confidence, action_fired,
             perf, finger_states, pinch_dist, debug_info,
             debug_mode, ts, hand_info="", palm_facing="", num_hands=0):

        h, w = frame.shape[:2]

        if action_fired:
            self._action_text  = action_fired
            self._action_until = ts + 2.0
            self._action_hist.append((ts, action_fired))

        # Track gesture hold duration
        if gesture != G.NONE and gesture == self._gesture_hold_name:
            pass  # still holding
        else:
            self._gesture_hold_start = ts
            self._gesture_hold_name = gesture

        hold_dur = ts - self._gesture_hold_start if gesture != G.NONE else 0

        # ╔══════════════════════════════════════════╗
        # ║  TOP BAR — Status + FPS + Latency        ║
        # ╚══════════════════════════════════════════╝
        self._rounded_rect(frame, 0, 0, w, 48, self.BG_DARK, 0.8)

        # Title
        cv2.putText(frame, "TOUCHLESS HCI", (12, 20),
                    self.FONT, 0.45, self.ACCENT, 1, cv2.LINE_AA)

        # FPS (color-coded)
        fps = perf.fps
        fps_color = self.GREEN if fps >= 15 else self.YELLOW if fps >= 10 else self.RED
        cv2.putText(frame, "FPS", (12, 40),
                    self.FONT_SM, 0.9, self.DIM, 1, cv2.LINE_AA)
        cv2.putText(frame, "{:.0f}".format(fps), (42, 40),
                    self.FONT, 0.5, fps_color, 2, cv2.LINE_AA)

        # Latency
        lat = perf.latency_ms
        lat_color = self.GREEN if lat < 80 else self.YELLOW if lat < 150 else self.RED
        cv2.putText(frame, "LAT", (100, 40),
                    self.FONT_SM, 0.9, self.DIM, 1, cv2.LINE_AA)
        cv2.putText(frame, "{:.0f}ms".format(lat), (130, 40),
                    self.FONT, 0.45, lat_color, 1, cv2.LINE_AA)

        # Hand count indicator
        hand_txt = "No Hand"
        hand_col = self.DIM
        if num_hands == 1:
            hand_txt = hand_info if hand_info else "1 Hand"
            hand_col = self.CYAN
        elif num_hands >= 2:
            hand_txt = "Both Hands" if "BOTH" in hand_info.upper() else hand_info
            hand_col = self.BLUE_GLOW
        cv2.putText(frame, hand_txt, (w - 180, 20),
                    self.FONT, 0.45, hand_col, 1, cv2.LINE_AA)

        # Palm facing
        if palm_facing:
            pf_col = self.GREEN if palm_facing == "Front" else self.YELLOW
            cv2.putText(frame, "Palm: " + palm_facing, (w - 180, 40),
                        self.FONT, 0.4, pf_col, 1, cv2.LINE_AA)

        # ╔══════════════════════════════════════════╗
        # ║  CENTER — Action flash (when triggered)   ║
        # ╚══════════════════════════════════════════╝
        if ts < self._action_until:
            fade = min(1.0, (self._action_until - ts) / 1.0)
            # Big centered action text
            txt = self._action_text
            sz = cv2.getTextSize(txt, self.FONT, 1.0, 2)[0]
            tx = (w - sz[0]) // 2
            ty = h // 2 - 30
            # Glow background
            self._rounded_rect(frame, tx - 20, ty - 35, tx + sz[0] + 20, ty + 15,
                               self.BG_DARK, 0.7 * fade)
            intensity = int(255 * fade)
            cv2.putText(frame, txt, (tx, ty),
                        self.FONT, 1.0, (intensity, intensity, intensity), 2, cv2.LINE_AA)

        # ╔══════════════════════════════════════════╗
        # ║  RIGHT PANEL — Current gesture + conf     ║
        # ╚══════════════════════════════════════════╝
        pw = 200  # panel width
        px = w - pw - 8
        py = 55
        ph = 105
        self._rounded_rect(frame, px, py, w - 5, py + ph, self.BG_PANEL, 0.75)

        # Show what's detected (raw) in dim text
        raw_label = GESTURE_LABELS.get(raw_gesture, "") if raw_gesture else ""
        if raw_label and gesture == G.NONE:
            cv2.putText(frame, "det: " + raw_label, (px + 10, py + 22),
                        self.FONT, 0.4, self.DIM, 1, cv2.LINE_AA)
        
        # Show what's FIRED (smoothed) in bright text
        label = GESTURE_LABELS.get(gesture, "")
        g_col = self.ACCENT if gesture != G.NONE else self.DIM
        fired_text = label if label else ("---" if not raw_label else "")
        cv2.putText(frame, fired_text, (px + 10, py + 45),
                    self.FONT, 0.6, g_col, 2, cv2.LINE_AA)

        # Confidence bar
        cv2.putText(frame, "CONF", (px + 10, py + 66),
                    self.FONT_SM, 0.9, self.DIM, 1, cv2.LINE_AA)
        self._bar(frame, px + 55, py + 56, pw - 70, 12, confidence,
                  self.GREEN if confidence > 0.7 else self.YELLOW if confidence > 0.4 else self.RED)
        cv2.putText(frame, "{:.0%}".format(confidence), (px + 55, py + 80),
                    self.FONT, 0.35, self.WHITE, 1, cv2.LINE_AA)

        # Hold duration bar
        if gesture != G.NONE and hold_dur > 0.3:
            hold_pct = min(1.0, hold_dur / 3.0)
            cv2.putText(frame, "HOLD", (px + 10, py + 97),
                        self.FONT_SM, 0.9, self.DIM, 1, cv2.LINE_AA)
            self._bar(frame, px + 55, py + 87, pw - 70, 10, hold_pct, self.CYAN)
            cv2.putText(frame, "{:.1f}s".format(hold_dur), (px + 55, py + 103),
                        self.FONT, 0.3, self.GREY, 1, cv2.LINE_AA)

        # ╔══════════════════════════════════════════╗
        # ║  BOTTOM — Finger state + Debug            ║
        # ╚══════════════════════════════════════════╝
        if debug_mode:
            dbg_h = 100
            self._rounded_rect(frame, 5, h - dbg_h - 5, 310, h - 5,
                               self.BG_PANEL, 0.8)
            y0 = h - dbg_h + 12
            sc = 0.4

            # Finger states as visual blocks
            finger_names = ["THM", "IDX", "MID", "RNG", "PNK"]
            for i, name in enumerate(finger_names):
                fx = 12 + i * 58
                on = finger_states[i] if i < len(finger_states) else False
                color = self.GREEN if on else (60, 60, 60)
                cv2.rectangle(frame, (fx, y0), (fx + 48, y0 + 18), color, -1)
                cv2.rectangle(frame, (fx, y0), (fx + 48, y0 + 18), (100, 100, 100), 1)
                txt_col = self.WHITE if on else self.DIM
                cv2.putText(frame, name, (fx + 6, y0 + 14),
                            self.FONT_SM, 0.85, txt_col, 1, cv2.LINE_AA)

            y0 += 26
            # Timing info
            cv2.putText(frame, "INF:{:.0f}ms CLS:{:.0f}ms".format(
                perf.inference_ms, perf.classify_ms), (12, y0),
                self.FONT, sc, self.GREY, 1, cv2.LINE_AA)
            y0 += 18
            # Debug string from classifier
            if debug_info:
                cv2.putText(frame, debug_info[:45], (12, y0),
                            self.FONT, 0.35, self.YELLOW, 1, cv2.LINE_AA)
            y0 += 18
            # Action history
            if self._action_hist:
                hist_str = " > ".join(a for _, a in list(self._action_hist)[-3:])
                cv2.putText(frame, hist_str, (12, y0),
                            self.FONT, 0.35, self.ACCENT, 1, cv2.LINE_AA)

        # ╔══════════════════════════════════════════╗
        # ║  BOTTOM CENTER — Confidence bar (always)  ║
        # ╚══════════════════════════════════════════╝
        if not debug_mode:
            bw, bh = 180, 10
            bx = (w - bw) // 2
            by = h - 25
            self._bar(frame, bx, by, bw, bh, confidence,
                      self.GREEN if confidence > 0.7 else self.YELLOW)
            label_short = label[:15] if label else ""
            if label_short:
                sz = cv2.getTextSize(label_short, self.FONT, 0.4, 1)[0]
                cv2.putText(frame, label_short, ((w - sz[0]) // 2, by - 6),
                            self.FONT, 0.4, self.WHITE, 1, cv2.LINE_AA)

        return frame


# =============================================================================
#  9. MAIN APPLICATION — orchestrates full pipeline (replaces your run())
# =============================================================================

class TouchlessMediaHCI:
    """
    Main application.  Preserves your class-based structure with all
    production-grade additions wired in.
    """

    def __init__(self):
        self.args = parse_args()

        # Logging
        logging.basicConfig(
            level=getattr(logging, self.args.log_level),
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[logging.StreamHandler(sys.stdout),
                      logging.FileHandler("gesture_hci.log", mode="w")],
        )
        self.log = logging.getLogger("HCI")

        # Player — auto-launch mpv
        SystemController.launch_player(
            video_path=self.args.video,
            video_dir=self.args.video_dir)

        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_draw  = mp.solutions.drawing_utils
        try:
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self.args.max_hands,
                min_detection_confidence=MP_CONFIDENCE,
                min_tracking_confidence=MP_TRACK_CONFIDENCE,
                model_complexity=MP_COMPLEXITY,
            )
        except TypeError:
            # Older MediaPipe versions don't support model_complexity
            logging.warning("model_complexity not supported — using default model")
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self.args.max_hands,
                min_detection_confidence=MP_CONFIDENCE,
                min_tracking_confidence=MP_TRACK_CONFIDENCE,
            )

        # Modules
        w = self.args.width;  h = self.args.height
        self.cam        = ThreadedCamera(self.args.camera_id, w, h,
                                         self.args.fps, not self.args.no_gstreamer)
        self.classifier = GestureClassifier()
        self.smoother   = GestureSmoother(cooldown_sec=self.args.cooldown)
        self.controller = SystemController(use_dbus=self.args.use_dbus)
        self.perf       = PerfMonitor(target_fps=self.args.target_fps,
                                       enable_csv=self.args.benchmark)
        self.overlay    = Overlay()

        # Pre-allocated RGB buffer for zero-copy conversion
        self._rgb_buf: Optional[np.ndarray] = None

        # State
        self._running   = False
        self._debug     = self.args.debug

        # Graceful shutdown
        signal.signal(signal.SIGINT,  self._sig)
        signal.signal(signal.SIGTERM, self._sig)

    def _sig(self, *_):
        self.log.info("Signal received → shutting down")
        self._running = False

    def run(self):
        self.log.info("=" * 55)
        self.log.info("  Touchless HCI — Jetson Nano")
        self.log.info("=" * 55)

        if not self.cam.start():
            self.log.error("Camera failed"); sys.exit(1)

        self._running = True
        self.log.info("Ready.  q=quit  d=debug  r=reset")

        fid = 0
        w, h = self.args.width, self.args.height

        try:
            while self._running:
                fid += 1
                self.perf.begin(fid)

                # Adaptive skip (with death-spiral protection)
                if not self.args.no_skip and self.perf.should_skip(enable=True):
                    # CRITICAL: still call end() so FPS EMA can recover
                    self.perf.end("")
                    time.sleep(0.001)  # yield CPU, don't spin
                    continue

                # 1. Capture
                ok, frame, _ = self.cam.read()
                if not ok:
                    if not self.cam.running:
                        self.log.error("Camera died"); break
                    time.sleep(0.005); continue

                frame = cv2.flip(frame, 1)  # mirror (your original)
                ts = time.time()

                # 2. MediaPipe inference
                self.perf.stage_start()
                # RGB conversion with pre-allocated buffer
                if self._rgb_buf is None or self._rgb_buf.shape != frame.shape:
                    self._rgb_buf = np.empty_like(frame)
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=self._rgb_buf)
                self._rgb_buf.flags.writeable = False
                results = self.hands.process(self._rgb_buf)
                self._rgb_buf.flags.writeable = True
                self.perf.stage_end("inference")

                # 3. Extract hand data + quality filter
                hands_data = []
                if results.multi_hand_landmarks:
                    for i, hlm in enumerate(results.multi_hand_landmarks):
                        label = "Right"
                        if (results.multi_handedness and
                                i < len(results.multi_handedness)):
                            label = results.multi_handedness[i].classification[0].label

                        # ── QUALITY GATE: reject low-quality detections ──
                        lm = hlm.landmark
                        wrist = lm[0]

                        # Reject if wrist is too close to frame edge (hand entering/leaving)
                        EDGE_MARGIN = 0.08  # 8% from edge
                        if (wrist.x < EDGE_MARGIN or wrist.x > 1 - EDGE_MARGIN or
                                wrist.y < EDGE_MARGIN or wrist.y > 1 - EDGE_MARGIN):
                            continue  # skip this hand

                        # Reject if hand is too small (far away / partial)
                        # Measure span: index MCP to pinky MCP
                        hand_span = math.sqrt(
                            (lm[5].x - lm[17].x)**2 + (lm[5].y - lm[17].y)**2)
                        if hand_span < 0.05:  # too small to classify reliably
                            continue

                        hands_data.append((lm, label))
                        # Draw landmarks with color coding per hand
                        if label == "Left":
                            # Green for left hand (user's right)
                            self.mp_draw.draw_landmarks(
                                frame, hlm, self.mp_hands.HAND_CONNECTIONS,
                                self.mp_draw.DrawingSpec(color=(80, 220, 120), thickness=2, circle_radius=2),
                                self.mp_draw.DrawingSpec(color=(80, 180, 100), thickness=2))
                        else:
                            # Blue for right hand (user's left)
                            self.mp_draw.draw_landmarks(
                                frame, hlm, self.mp_hands.HAND_CONNECTIONS,
                                self.mp_draw.DrawingSpec(color=(255, 180, 60), thickness=2, circle_radius=2),
                                self.mp_draw.DrawingSpec(color=(200, 140, 50), thickness=2))

                # 4. Classify
                self.perf.stage_start()
                raw_g, raw_conf, dbg = self.classifier.classify(hands_data, ts)
                self.perf.stage_end("classify")

                # Get finger states for debug display
                finger_states = []
                pinch_dist    = 0.0
                if hands_data:
                    lm = hands_data[0][0]
                    finger_states = self.classifier._finger_states(lm)
                    pinch_dist = self.classifier._dist2(
                        lm[4], lm[8])  # thumb tip vs index tip

                # 5. Smooth
                self.perf.stage_start()
                sm_g, sm_conf = self.smoother.process(raw_g, raw_conf, ts)
                self.perf.stage_end("smooth")

                # 6. Execute action
                action_label = ""
                if sm_g != G.NONE:
                    self.controller.execute(sm_g)
                    action_label = GESTURE_LABELS.get(sm_g, "")

                # 7. Display
                if not self.args.no_display:
                    # Only show gesture as "active" when smoother passes it through
                    # Show raw_g dimmed as "detected" (not "fired")
                    display_g = sm_g if sm_g != G.NONE else G.NONE
                    display_conf = sm_conf if sm_g != G.NONE else raw_conf * 0.5
                    frame = self.overlay.draw(
                        frame,
                        gesture=display_g,
                        raw_gesture=raw_g,
                        confidence=display_conf,
                        action_fired=action_label,
                        perf=self.perf,
                        finger_states=finger_states,
                        pinch_dist=pinch_dist,
                        debug_info=dbg,
                        debug_mode=self._debug,
                        ts=ts,
                        hand_info=self.classifier.last_hand_info,
                        palm_facing=self.classifier.last_palm_facing,
                        num_hands=len(hands_data),
                    )
                    cv2.imshow("Touchless HCI", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        self.log.info("Quit (q)"); break
                    elif key == ord('d'):
                        self._debug = not self._debug
                        self.log.info(f"Debug: {'ON' if self._debug else 'OFF'}")
                    elif key == ord('r'):
                        self.smoother.reset()
                        self.classifier.reset()
                        self.log.info("State reset")

                # 8. End frame
                gname = sm_g.name if sm_g != G.NONE else ""
                self.perf.end(gname)

        except Exception as e:
            self.log.error(f"Fatal: {e}", exc_info=True)
        finally:
            self._shutdown()

    def _shutdown(self):
        self._running = False
        self.cam.stop()
        self.hands.close()
        self.perf.close()
        cv2.destroyAllWindows()

        # Smoother stats
        s = self.smoother
        self.log.info(f"Smoother: raw={s.total_raw} → out={s.total_out} "
                      f"(filtered {(1 - s.total_out/max(1,s.total_raw))*100:.0f}%)")

        # Action history
        hist = self.controller.history
        if hist:
            counts = Counter(label for _, label, _ in hist)
            self.log.info(f"Actions: {dict(counts)}")

        self.log.info("Shutdown complete")


# =============================================================================
#  10. ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    hci = TouchlessMediaHCI()
    hci.run()
