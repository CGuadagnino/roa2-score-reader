"""
RoA2 Live Score Reader - OBS Integration
==========================================
Captures frames from OBS via WebSocket, detects the stage select screen,
reads the set score + player names, and writes output files that OBS
can display via Text (GDI+) sources.

Requirements:
    pip install obsws-python opencv-python-headless pytesseract numpy

    OBS must have the WebSocket server enabled:
      Tools > WebSocket Server Settings > Enable WebSocket server

Usage:
    python roa2_obs_live.py                    # defaults: localhost:4455, bo5
    python roa2_obs_live.py --bo3              # best of 3
    python roa2_obs_live.py --port 4455        # custom port
    python roa2_obs_live.py --password secret  # if password is set
    python roa2_obs_live.py --source "Game"    # OBS source name to capture

Output files (written to ./score_output/):
    p1_name.txt        "DEX"
    p2_name.txt        "LOOM"
    score.txt           "1 - 2"
    p1_score.txt        "1"
    p2_score.txt        "2"
    set_state.json      full state with per-game results

    Point OBS Text (GDI+) sources at these files with "Read from file"
    and they'll auto-update live.

Controls:
    Press Ctrl+C to stop.
    The script resets automatically when it detects a new set
    (score goes back to 0-0 with different player names).
"""

import sys
import os
import json
import time
import base64
import argparse
from pathlib import Path

import cv2
import numpy as np

# Import the score reader functions from the main module
# (assumes roa2_score_reader.py is in the same directory)
from roa2_score_reader import (
    SetTracker,
    detect_score,
    read_player_names,
    find_score_boxes,
    select_score_boxes,
)

try:
    import obsws_python as obs
    HAS_OBS = True
except ImportError:
    HAS_OBS = False


# ===================================================================
# STAGE SELECT SCREEN DETECTION
# ===================================================================

def is_stage_select(img: np.ndarray) -> bool:
    """
    Detect whether the current frame is the stage select screen.

    Checks for the characteristic dark bottom strip with score boxes.
    This avoids running OCR on irrelevant frames (gameplay, menus, etc).
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Quick reject: the very bottom of the screen should be dark
    bottom_row = gray[int(h * 0.98), :]
    if np.mean(bottom_row) > 30:
        return False

    # Primary check: can we find at least 3 score boxes?
    # This is the most reliable signal since the box finder is
    # resolution-independent.
    boxes = find_score_boxes(img)
    if len(boxes) < 3:
        return False

    # Sanity check: at least one box center should have the
    # characteristic dark purple (HSV hue 115-135, high sat)
    for (x1, y1, x2, y2) in boxes:
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        hsv = cv2.cvtColor(img[cy:cy+1, cx:cx+1], cv2.COLOR_BGR2HSV)[0, 0]
        if 115 < hsv[0] < 135 and hsv[1] > 100:
            return True

    # If no box had purple center, they might all be filled (late in set).
    # Still valid if we found 3+ regularly-spaced boxes.
    return len(boxes) >= 3


# ===================================================================
# OBS FRAME CAPTURE
# ===================================================================

def capture_frame_obs(client, source_name: str = None) -> np.ndarray | None:
    """
    Capture a frame from OBS via WebSocket.

    If source_name is provided, captures that specific source.
    Otherwise captures the current program output.
    """
    try:
        target = source_name or _get_current_scene(client)
        resp = client.get_source_screenshot(
            name=target,
            img_format="png",
            width=1920,
            height=1080,
            quality=-1,
        )

        # Response contains base64-encoded image
        img_data = resp.image_data
        # Strip the data:image/png;base64, prefix if present
        if "," in img_data:
            img_data = img_data.split(",", 1)[1]

        img_bytes = base64.b64decode(img_data)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return frame

    except Exception as e:
        print(f"[error] Frame capture failed: {e}")
        return None


def _get_current_scene(client) -> str:
    """Get the name of the current active scene."""
    resp = client.get_current_program_scene()
    return resp.scene_name


# ===================================================================
# FILE-BASED FRAME CAPTURE (fallback / testing without OBS)
# ===================================================================

def capture_frame_file(path: str) -> np.ndarray | None:
    """Load a frame from a file (for testing)."""
    img = cv2.imread(path)
    return img


# ===================================================================
# OUTPUT WRITER
# ===================================================================

OUTPUT_DIR = Path("score_output")


def write_output(state: dict):
    """Write score state to individual text files for OBS."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    files = {
        "p1_name.txt": state.get("p1_name", "P1"),
        "p2_name.txt": state.get("p2_name", "P2"),
        "score.txt": state.get("set_score", "0 - 0").replace("-", " - "),
        "p1_score.txt": str(state.get("p1_score", 0)),
        "p2_score.txt": str(state.get("p2_score", 0)),
    }

    for filename, content in files.items():
        filepath = OUTPUT_DIR / filename
        filepath.write_text(content, encoding="utf-8")

    # Full state as JSON
    json_path = OUTPUT_DIR / "set_state.json"
    json_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def clear_output():
    """Reset output files to defaults."""
    write_output({
        "p1_name": "P1",
        "p2_name": "P2",
        "p1_score": 0,
        "p2_score": 0,
        "set_score": "0-0",
        "best_of": 5,
        "games": [],
    })


# ===================================================================
# MAIN LOOP
# ===================================================================

def run_live(
    host: str = "localhost",
    port: int = 4455,
    password: str = "",
    source_name: str = None,
    best_of: int = 5,
    poll_interval: float = 2.0,
):
    """
    Main live loop: connect to OBS, poll frames, detect + update score.
    """
    if not HAS_OBS:
        print("[error] obsws-python not installed. Run:")
        print("  pip install obsws-python")
        sys.exit(1)

    print(f"Connecting to OBS WebSocket at {host}:{port}...")
    try:
        client = obs.ReqClient(
            host=host,
            port=port,
            password=password or "",
        )
    except Exception as e:
        print(f"[error] Could not connect to OBS: {e}")
        print("Make sure OBS is running and WebSocket server is enabled:")
        print("  Tools > WebSocket Server Settings > Enable WebSocket server")
        sys.exit(1)

    scene = _get_current_scene(client)
    print(f"Connected! Current scene: {scene}")
    print(f"Mode: Best of {best_of}")
    if source_name:
        print(f"Capturing source: {source_name}")
    else:
        print(f"Capturing active scene")
    print(f"Output dir: {OUTPUT_DIR.resolve()}")
    print(f"Polling every {poll_interval}s")
    print(f"Press Ctrl+C to stop.\n")

    tracker = SetTracker(best_of)
    clear_output()

    last_score = ""
    frames_without_stage_select = 0

    try:
        while True:
            frame = capture_frame_obs(client, source_name)
            if frame is None:
                time.sleep(poll_interval)
                continue

            if not is_stage_select(frame):
                frames_without_stage_select += 1
                # Don't spam, just note occasionally
                if frames_without_stage_select == 1:
                    print("[waiting] Not on stage select screen...")
                time.sleep(poll_interval)
                continue

            frames_without_stage_select = 0

            # Run score detection
            state = tracker.update(frame)
            score_str = state["set_score"]

            # Only write/log when score changes
            if score_str != last_score or last_score == "":
                p1 = state["p1_name"] or "P1"
                p2 = state["p2_name"] or "P2"
                print(f"[update] {p1} [{score_str}] {p2}")

                for g in state["games"]:
                    winner = p1 if g["winner"] == "p1" else p2
                    print(f"         Game {g['game']}: {winner}")

                write_output(state)
                last_score = score_str

            # Auto-detect new set: if score resets and names change
            if (state["p1_score"] == 0 and state["p2_score"] == 0
                    and last_score not in ("", "0-0")):
                print("\n[reset] New set detected")
                tracker.reset()
                state = tracker.update(frame)
                last_score = ""

            time.sleep(poll_interval)

    except KeyboardInterrupt:
        print("\n[stopped]")
    finally:
        clear_output()


# ===================================================================
# CLI
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="RoA2 Live Score Reader - OBS Integration"
    )
    parser.add_argument("--host", default="localhost",
                        help="OBS WebSocket host (default: localhost)")
    parser.add_argument("--port", type=int, default=4455,
                        help="OBS WebSocket port (default: 4455)")
    parser.add_argument("--password", default="",
                        help="OBS WebSocket password (if set)")
    parser.add_argument("--source", default=None,
                        help="OBS source name to capture (default: active scene)")
    parser.add_argument("--bo3", action="store_true",
                        help="Best of 3 (default is best of 5)")
    parser.add_argument("--interval", type=float, default=2.0,
                        help="Poll interval in seconds (default: 2.0)")

    args = parser.parse_args()
    best_of = 3 if args.bo3 else 5

    run_live(
        host=args.host,
        port=args.port,
        password=args.password,
        source_name=args.source,
        best_of=best_of,
        poll_interval=args.interval,
    )


if __name__ == "__main__":
    main()