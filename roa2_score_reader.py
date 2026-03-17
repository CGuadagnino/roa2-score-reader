import sys
import json
import cv2
import numpy as np

try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False


def find_score_boxes(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Dynamically locate score boxes by scanning the bottom strip.
    Returns list of (x1, y1, x2, y2) bounding boxes.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Vertical extent: scan bottom-up, skip thin strips (version text etc)
    x_mid = w // 2
    y_top = y_bot = 0
    in_region = False
    region_bot = 0
    min_region_height = int(h * 0.04)  # score boxes are at least 4% of height

    for y in range(h - 1, int(h * 0.80), -1):
        v = gray[y, x_mid]
        if not in_region and v > 25:
            region_bot = y
            in_region = True
        elif in_region and v <= 18:
            region_height = region_bot - y
            if region_height >= min_region_height:
                y_top = y
                y_bot = region_bot
                break
            # Too thin, keep scanning
            in_region = False

    if y_top == 0:
        y_top = int(h * 0.88)
    if y_bot == 0:
        y_bot = int(h * 0.97)

    # Horizontal scan for box edges
    y_scan = (y_top + y_bot) // 2
    row = gray[y_scan, :]
    scan_start = int(w * 0.25)
    scan_end = int(w * 0.75)

    raw_boxes = []
    in_box = False
    box_start = 0
    for x in range(scan_start, scan_end):
        if not in_box and row[x] > 25:
            box_start = x
            in_box = True
        elif in_box and row[x] <= 18:
            raw_boxes.append((box_start, y_top, x, y_bot))
            in_box = False
    if in_box:
        raw_boxes.append((box_start, y_top, scan_end, y_bot))

    if len(raw_boxes) < 2:
        return raw_boxes

    # Filter by width consistency
    widths = [x2 - x1 for (x1, _, x2, _) in raw_boxes]
    median_w = np.median(widths)
    candidates = [b for b in raw_boxes
                  if abs((b[2] - b[0]) - median_w) <= median_w * 0.20]

    return candidates


def select_score_boxes(
    candidates: list[tuple[int, int, int, int]],
    best_of: int = 5,
) -> list[tuple[int, int, int, int]]:
    """
    From candidates (may include character icon thumbnails), select
    exactly `best_of` boxes by finding the most regularly-spaced window.
    """
    if len(candidates) <= best_of:
        return candidates

    best_var = float("inf")
    best_start = 0
    for start in range(len(candidates) - best_of + 1):
        window = candidates[start:start + best_of]
        w_list = [b[2] - b[0] for b in window]
        g_list = [window[i + 1][0] - window[i][2]
                  for i in range(len(window) - 1)]
        var = float(np.var(w_list) + np.var(g_list))
        if var < best_var:
            best_var = var
            best_start = start

    return candidates[best_start:best_start + best_of]


def classify_box(box_roi: np.ndarray) -> str:
    """Classify a box ROI as 'empty', 'p1', or 'p2'."""
    bh, bw = box_roi.shape[:2]
    margin = max(int(bw * 0.2), 4)

    center = box_roi[margin:bh - margin, margin:bw - margin]
    if center.size == 0:
        return "empty"

    center_hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    h_mean = center_hsv[:, :, 0].mean()
    s_mean = center_hsv[:, :, 1].mean()
    v_mean = center_hsv[:, :, 2].mean()

    if 115 < h_mean < 135 and s_mean > 140 and v_mean < 160:
        return "empty"

    # Filled: check border BGR channels
    border_px = np.vstack([
        box_roi[:margin, :].reshape(-1, 3),
        box_roi[bh - margin:, :].reshape(-1, 3),
        box_roi[:, :margin].reshape(-1, 3),
        box_roi[:, bw - margin:].reshape(-1, 3),
    ]).astype(np.float32)

    hsv_border = cv2.cvtColor(
        border_px.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV
    )[0]
    colored = border_px[hsv_border[:, 1] > 80]

    if len(colored) < 10:
        center_gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
        return "filled" if center_gray.std() > 20 else "empty"

    mean_bgr = colored.mean(axis=0)
    if mean_bgr[2] > mean_bgr[0]:   # R > B -> P1 orange/gold
        return "p1"
    elif mean_bgr[0] > mean_bgr[2]: # B > R -> P2 cyan/blue
        return "p2"

    return "filled"


def detect_score(img: np.ndarray, best_of: int = 5) -> dict:
    """
    Detect set score from a stage select screenshot.

    Returns:
        boxes: list of {bbox, state} per game slot
        p1_score, p2_score: ints
    """
    candidates = find_score_boxes(img)
    boxes = select_score_boxes(candidates, best_of)

    results = []
    for (x1, y1, x2, y2) in boxes:
        roi = img[y1:y2, x1:x2]
        state = classify_box(roi)
        results.append({"bbox": [x1, y1, x2, y2], "state": state})

    p1 = sum(1 for b in results if b["state"] == "p1")
    p2 = sum(1 for b in results if b["state"] == "p2")

    return {"boxes": results, "p1_score": p1, "p2_score": p2}

def _find_text_cols(strip_gray: np.ndarray, threshold: int = 160):
    """Find the rightmost cluster of bright columns (text after icon)."""
    bright = strip_gray > threshold
    cols = np.where(bright.sum(axis=0) >= 2)[0]
    if len(cols) == 0:
        return None
    diffs = np.diff(cols)
    gaps = np.where(diffs > 10)[0]
    start = cols[gaps[-1] + 1] if len(gaps) > 0 else cols[0]
    return (start, cols[-1])


def _ocr_strip(img: np.ndarray, y1: int, y2: int, x0: int, x1: int,
               threshold: int = 160, scale: int = 6) -> str:
    """Extract white text from a horizontal strip via Tesseract."""
    if not HAS_TESSERACT:
        return ""

    strip = img[y1:y2, x0:x1]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    cols = _find_text_cols(gray, threshold)
    if cols is None:
        return ""

    pad = 5
    crop = strip[:, max(cols[0] - pad, 0):min(cols[1] + pad, strip.shape[1])]
    if crop.size == 0:
        return ""

    scaled = cv2.resize(crop, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_CUBIC)
    gray_s = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray_s, threshold, 255, cv2.THRESH_BINARY)

    wl = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
    text = pytesseract.image_to_string( # type: ignore
        thresh, config=f"--psm 7 --oem 3 -c tessedit_char_whitelist={wl}"
    ).strip()

    while text and not text[0].isalnum():
        text = text[1:]
    return " ".join(text.split())


def read_player_names(img: np.ndarray) -> tuple[str, str]:
    """Return (p1_name, p2_name) from the bottom panel."""
    h, w = img.shape[:2]
    y1, y2 = int(h * 0.905), int(h * 0.935)

    p1 = _ocr_strip(img, y1, y2, int(w * 0.10), int(w * 0.32), threshold=160)
    p2 = _ocr_strip(img, y1, y2, int(w * 0.68), int(w * 0.82), threshold=160)
    return p1, p2

ROSTER = [
    "CLAIREN", "FLEET", "FORSBURN", "KRAGG", "LOXODONT",
    "MAYPUL", "ORCANE", "RANNO", "WRASTOR", "ZETTERBURN",
    "ETALUS", "OLYMPIA", "ABSA", "GALVAN",
    "LA REINA", "SLADE",
]


def _fuzzy_match_character(ocr_text: str) -> str:
    """Match raw OCR output to the closest character in the RoA2 roster."""
    if not ocr_text:
        return ""

    text = ocr_text.upper().strip()

    # Direct match
    for name in ROSTER:
        if text == name.replace(" ", ""):
            return name

    best_name = ""
    best_score = 0

    for name in ROSTER:
        clean = name.replace(" ", "")

        # Roster name contained in OCR text (handles leading junk)
        if clean in text:
            return name

        # OCR text contained in roster name (handles partial reads)
        if text in clean:
            score = len(text) / len(clean)
            if score > best_score:
                best_score = score
                best_name = name
            continue

        # Alignment-based similarity (handles OCR char substitutions)
        max_common = 0
        for offset in range(-len(text), len(clean)):
            common = sum(
                1 for i in range(len(text))
                if 0 <= i + offset < len(clean) and text[i] == clean[i + offset]
            )
            max_common = max(max_common, common)

        score = max_common / max(len(text), len(clean))
        if score > best_score:
            best_score = score
            best_name = name

    return best_name if best_score > 0.5 else ""


def read_characters(img: np.ndarray) -> tuple[str, str]:
    """Return (p1_character, p2_character) from the bottom panel."""
    h, w = img.shape[:2]
    y1, y2 = int(h * 0.93), int(h * 0.96)

    p1_raw = _ocr_strip(img, y1, y2, int(w * 0.10), int(w * 0.32), threshold=120)
    p2_raw = _ocr_strip(img, y1, y2, int(w * 0.68), int(w * 0.82), threshold=120)

    p1 = _fuzzy_match_character(p1_raw)
    p2 = _fuzzy_match_character(p2_raw)
    return p1, p2
class SetTracker:


    def __init__(self, best_of: int = 5):
        self.best_of = best_of
        self.p1_name: str = ""
        self.p2_name: str = ""
        self.p1_char: str = ""
        self.p2_char: str = ""
        self.games: list[dict] = []
        self._prev_score = (0, 0)

    def update(self, img: np.ndarray) -> dict:
        """
        Process a stage select screenshot and update set state.

        Returns the current state dict.
        """
        # Read names (cache from first successful read)
        if not self.p1_name or not self.p2_name:
            p1, p2 = read_player_names(img)
            if p1:
                self.p1_name = p1
            if p2:
                self.p2_name = p2

        # Read current characters (update every frame since players
        # can switch between games)
        c1, c2 = read_characters(img)
        if c1:
            self.p1_char = c1
        if c2:
            self.p2_char = c2

        # Detect score
        score = detect_score(img, self.best_of)
        p1_score = score["p1_score"]
        p2_score = score["p2_score"]

        # If score advanced, record new game(s) with current characters
        new_p1 = p1_score - self._prev_score[0]
        new_p2 = p2_score - self._prev_score[1]

        for _ in range(new_p1):
            self.games.append({
                "game": len(self.games) + 1,
                "winner": "p1",
                "p1_char": self.p1_char or None,
                "p2_char": self.p2_char or None,
            })

        for _ in range(new_p2):
            self.games.append({
                "game": len(self.games) + 1,
                "winner": "p2",
                "p1_char": self.p1_char or None,
                "p2_char": self.p2_char or None,
            })

        self._prev_score = (p1_score, p2_score)

        return self.state()

    def state(self) -> dict:
        p1 = sum(1 for g in self.games if g["winner"] == "p1")
        p2 = sum(1 for g in self.games if g["winner"] == "p2")
        return {
            "p1_name": self.p1_name,
            "p2_name": self.p2_name,
            "p1_char": self.p1_char,
            "p2_char": self.p2_char,
            "p1_score": p1,
            "p2_score": p2,
            "set_score": f"{p1}-{p2}",
            "best_of": self.best_of,
            "games": self.games,
        }

    def reset(self):
        """Reset for a new set."""
        self.p1_name = ""
        self.p2_name = ""
        self.p1_char = ""
        self.p2_char = ""
        self.games = []
        self._prev_score = (0, 0)


def extract(img_path: str, best_of: int = 5, debug: bool = False) -> dict:
    """One-shot: load image, detect score + names, return state."""
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {img_path}")

    tracker = SetTracker(best_of)
    result = tracker.update(img)

    if debug:
        _save_debug(img, detect_score(img, best_of), result)

    return result


def _save_debug(img, score_data, result):
    out = img.copy()
    colors = {"empty": (128, 128, 128), "p1": (0, 140, 255),
              "p2": (255, 200, 0), "filled": (0, 0, 255)}

    for b in score_data["boxes"]:
        x1, y1, x2, y2 = b["bbox"]
        c = colors.get(b["state"], (0, 0, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 3)
        cv2.putText(out, b["state"].upper(), (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)

    label = f"{result['p1_name']} [{result['set_score']}] {result['p2_name']}"
    cv2.putText(out, label, (40, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    cv2.imwrite("debug_output.png", out)
    print(f"[debug] -> debug_output.png")


# ===================================================================
# CLI
# ===================================================================

def main():
    debug = "--debug" in sys.argv
    bo3 = "--bo3" in sys.argv
    best_of = 3 if bo3 else 5
    args = [a for a in sys.argv[1:] if not a.startswith("--")]

    if not args:
        print("Usage: python roa2_score_reader.py [--debug] [--bo3] <screenshot.png>")
        sys.exit(1)

    result = extract(args[0], best_of=best_of, debug=debug)

    print()
    print("=" * 48)
    print(f"  {result['p1_name'] or 'P1'} [{result['set_score']}] "
          f"{result['p2_name'] or 'P2'}  (Bo{result['best_of']})")
    print("=" * 48)
    for g in result["games"]:
        winner = result["p1_name"] if g["winner"] == "p1" else result["p2_name"]
        w_char = g.get("p1_char") if g["winner"] == "p1" else g.get("p2_char")
        char_str = f" {w_char}" if w_char else ""
        print(f"  Game {g['game']}: {winner} wins{char_str}")
    remaining = best_of - len(result["games"])
    for i in range(remaining):
        print(f"  Game {len(result['games']) + i + 1}: ---")
    print("=" * 48)

    if debug:
        print(f"\n{json.dumps(result, indent=2)}")


if __name__ == "__main__":
    main()