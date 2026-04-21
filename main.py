import cv2
import numpy as np
import math
import time

# ─── Filter Matrix ─────────────────────────────────────────────────────────────
SEPIA_M = np.array([
    [0.272, 0.534, 0.131],
    [0.349, 0.686, 0.168],
    [0.393, 0.769, 0.189]
])

FILTERS = ["NORMAL", "GRAYSCALE", "SEPIA", "NEGATIVE", "BLUR", "CARTOON"]

# ─── ROI Settings ──────────────────────────────────────────────────────────────
ROI_X1, ROI_Y1 = 80, 80
ROI_X2, ROI_Y2 = 380, 380
MIN_HAND_AREA   = 8000


# ══════════════════════════════════════════════════════════════════════════════
# FILTER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def apply_filter(img, name):
    """Apply the named filter to img and return the result."""
    if name == "NORMAL":
        return img.copy()

    if name == "GRAYSCALE":
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    if name == "SEPIA":
        out = np.clip(cv2.transform(img, SEPIA_M), 0, 255).astype(np.uint8)
        return out

    if name == "NEGATIVE":
        return cv2.bitwise_not(img)

    if name == "BLUR":
        return cv2.GaussianBlur(img, (21, 21), 0)

    if name == "CARTOON":
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.adaptiveThreshold(
            cv2.medianBlur(gray, 7), 255,
            cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2
        )
        color = cv2.bilateralFilter(img, 9, 75, 75)
        return cv2.bitwise_and(color, color, mask=edges)

    return img.copy()


# ══════════════════════════════════════════════════════════════════════════════
# SKIN SEGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

def get_skin_mask(roi):
    """
    Dual colour-space skin segmentation (YCrCb ∩ HSV).
    Returns a clean binary mask of the hand region.
    """
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    hsv   = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    mask_y = cv2.inRange(ycrcb,
                         np.array([0,  133,  77], np.uint8),
                         np.array([255, 173, 127], np.uint8))
    mask_h = cv2.inRange(hsv,
                         np.array([0,  15,  60], np.uint8),
                         np.array([20, 170, 255], np.uint8))

    mask   = cv2.bitwise_and(mask_y, mask_h)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask   = cv2.dilate(mask, kernel, iterations=1)
    return mask


# ══════════════════════════════════════════════════════════════════════════════
# GESTURE DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def angle_at_far(start, end, far):
    """
    Law of Cosines: angle at the 'far' (valley) vertex of the
    triangle formed by a convexity defect triplet.
    """
    a = math.hypot(end[0]-start[0], end[1]-start[1])
    b = math.hypot(far[0]-start[0], far[1]-start[1])
    c = math.hypot(end[0]-far[0],   end[1]-far[1])
    cos_a = (b**2 + c**2 - a**2) / (2*b*c + 1e-6)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))


def count_finger_valleys(defects, contour, roi, draw=True):
    """
    Count inter-finger valleys (angle < 90°, depth ≥ 15 px).
    Returns (valley_count, list_of_valley_points).
    """
    valleys = []
    if defects is None:
        return 0, valleys

    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]
        if d / 256.0 < 15:          # skip shallow / noise defects
            continue
        start = tuple(contour[s][0])
        end   = tuple(contour[e][0])
        far   = tuple(contour[f][0])
        if angle_at_far(start, end, far) <= 90:
            valleys.append(far)
            if draw:
                cv2.circle(roi, far, 7, (255, 80, 0), -1)

    return len(valleys), valleys


def detect_gesture(defect_count):
    """
    Map valley count → gesture name.

    Assignment rules
    ─────────────────────────────────────────────────────────
    Thumb touches INDEX finger  → capture photo
      • Thumb + index touching leaves 3 open gaps  ➜  defects == 3
      • (Middle, ring, pinky stay spread open)

    Thumb touches ANY OTHER finger → change filter
      • Thumb + middle  → 2 gaps open          ➜  defects == 2
      • Thumb + ring    → 1 gap open           ➜  defects == 1
      • Thumb + pinky   → 0 gaps (fist-ish)    ➜  defects == 0
      • Open palm (all spread)                 ➜  defects >= 4  (no action)
    """
    if defect_count == 3:
        return "CAPTURE"                  # thumb–index pinch
    elif defect_count in (0, 1, 2):
        return "CHANGE_FILTER"            # thumb–other pinch
    else:
        return "NONE"                     # open hand / unrecognised


# ══════════════════════════════════════════════════════════════════════════════
# UI HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def draw_hud(frame, filter_name, gesture, fps, msg=""):
    """Draw a clean HUD overlay on the frame."""
    h, w = frame.shape[:2]

    # Top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 65), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Current filter name
    cv2.putText(frame, f"Filter: {filter_name}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2)

    # Gesture status
    g_color = (0, 255, 80) if gesture == "CAPTURE" else \
              (0, 140, 255) if gesture == "CHANGE_FILTER" else \
              (180, 180, 180)
    cv2.putText(frame, f"Gesture: {gesture}", (12, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, g_color, 2)

    # FPS
    cv2.putText(frame, f"FPS {fps:.0f}", (w-100, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

    # ROI border
    cv2.rectangle(frame, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), (0, 255, 100), 2)
    cv2.putText(frame, "Hand ROI", (ROI_X1, ROI_Y1-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1)

    # Centred flash message
    if msg:
        cv2.putText(frame, msg, (w//2 - 200, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)

    # Legend
    legend = [
        "Thumb+Index   -> CAPTURE",
        "Thumb+Other   -> FILTER",
        "Q             -> Quit",
        "ESC           -> Unfreeze",
    ]
    for i, line in enumerate(legend):
        cv2.putText(frame, line, (w - 310, h - 15 - i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    cur_idx        = 0          # current filter index
    last_gesture   = "NONE"
    last_action_t  = 0.0
    ACTION_COOLDOWN = 2.0       # seconds between gesture triggers

    paused       = False
    freeze_frame = None
    flash_msg    = ""
    flash_until  = 0.0

    prev_t = time.time()

    print("=" * 50)
    print("  Gesture Photo App  |  Pure OpenCV")
    print("=" * 50)
    print("  Thumb + Index  →  Capture photo")
    print("  Thumb + Other  →  Change filter")
    print("  Q              →  Quit")
    print("  ESC            →  Unfreeze after capture")
    print("=" * 50)

    while True:
        # ── Frozen / capture preview ──────────────────────────────────────
        if paused:
            cv2.imshow("Gesture Photo App", freeze_frame)
            k = cv2.waitKey(10) & 0xFF
            if k == ord("q"):
                break
            if k == 27:                  # ESC → back to live
                paused = False
            continue

        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        roi = frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2].copy()

        # ── Skin segmentation ────────────────────────────────────────────
        mask     = get_skin_mask(roi)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        gesture       = "NONE"
        defect_count  = 0

        if contours:
            contour = max(contours, key=cv2.contourArea)

            if cv2.contourArea(contour) > MIN_HAND_AREA:
                hull    = cv2.convexHull(contour)
                hull_idx = cv2.convexHull(contour, returnPoints=False)

                try:
                    defects = cv2.convexityDefects(contour, hull_idx)
                except cv2.error:
                    defects = None

                # Count valleys and draw dots
                defect_count, _ = count_finger_valleys(defects, contour, roi)

                # Draw contour + hull
                cv2.drawContours(roi, [contour], -1, (0, 255, 0),   2)
                cv2.drawContours(roi, [hull],    -1, (0, 100, 255), 2)

                # Valley count label inside ROI
                cv2.putText(roi, f"Valleys: {defect_count}", (5, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

                gesture = detect_gesture(defect_count)

        # Paste ROI back
        frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2] = roi

        # ── Action execution with cooldown ───────────────────────────────
        current_t = time.time()
        if gesture != "NONE" and (current_t - last_action_t) > ACTION_COOLDOWN:

            if gesture == "CAPTURE":
                filtered = apply_filter(frame, FILTERS[cur_idx])
                fname    = f"photo_{int(current_t)}.jpg"
                cv2.imwrite(fname, filtered)
                print(f"[SNAP] Saved → {fname}")

                flash_msg   = f"CAPTURED!  ({fname})"
                flash_until = current_t + 2.0
                freeze_frame = filtered.copy()
                draw_hud(freeze_frame, FILTERS[cur_idx], gesture,
                         0, "CAPTURED!  Press ESC to resume")
                paused = True

            elif gesture == "CHANGE_FILTER":
                cur_idx    = (cur_idx + 1) % len(FILTERS)
                flash_msg  = f"Filter → {FILTERS[cur_idx]}"
                flash_until = current_t + 1.0
                print(f"[FILTER] → {FILTERS[cur_idx]}")

            last_action_t = current_t

        last_gesture = gesture

        # ── Apply filter & HUD ───────────────────────────────────────────
        now     = time.time()
        fps     = 1.0 / max(now - prev_t, 1e-6)
        prev_t  = now

        out = apply_filter(frame, FILTERS[cur_idx])
        msg = flash_msg if now < flash_until else ""
        draw_hud(out, FILTERS[cur_idx], gesture, fps, msg)

        cv2.imshow("Gesture Photo App", out)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Session ended.")


if __name__ == "__main__":
    main()