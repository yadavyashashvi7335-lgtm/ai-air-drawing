"""
AI Air Drawing v2 - Two Hands, Independent Colors, Gesture Eraser

Tech Stack: Python, OpenCV, MediaPipe, NumPy

GESTURES (per hand, works independently for Left and Right):
    - Index finger up only          -> DRAW
    - Index + middle finger up      -> MOVE (pen up, no drawing)
    - All 5 fingers up (open palm)  -> ERASE (rubs out a circle wherever your palm goes)
    - Touch a swatch in the on-screen palette with your index fingertip
      (while in DRAW mode) -> sets THAT hand's color

Keyboard (applies to both hands' default on next detection, plus quick access):
    C - Clear whole canvas
    Q - Quit
"""

import cv2
import numpy as np
import mediapipe as mp

# ---------------- Setup ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# Palette colors (BGR)
palette = [
    ("White", (255, 255, 255)),
    ("Red", (0, 0, 255)),
    ("Green", (0, 255, 0)),
    ("Blue", (255, 0, 0)),
    ("Yellow", (0, 255, 255)),
    ("Pink", (255, 0, 255)),
]

SWATCH_SIZE = 60
SWATCH_MARGIN = 10
SWATCH_TOP = 70

ERASER_RADIUS = 45
BRUSH_THICKNESS = 8

# Per-hand state, keyed by handedness label ("Left" / "Right")
hand_color = {"Left": (0, 0, 255), "Right": (255, 0, 255)}  # default Red / Pink
hand_prev_point = {"Left": (0, 0), "Right": (0, 0)}

canvas = None


def get_palette_rects(frame_w):
    """Returns list of (name, color, (x1,y1,x2,y2)) for each swatch, right side of screen."""
    rects = []
    x1 = frame_w - SWATCH_SIZE - SWATCH_MARGIN
    x2 = frame_w - SWATCH_MARGIN
    for i, (name, color) in enumerate(palette):
        y1 = SWATCH_TOP + i * (SWATCH_SIZE + SWATCH_MARGIN)
        y2 = y1 + SWATCH_SIZE
        rects.append((name, color, (x1, y1, x2, y2)))
    return rects


def point_in_rect(px, py, rect):
    x1, y1, x2, y2 = rect
    return x1 <= px <= x2 and y1 <= py <= y2


def fingers_up(hand_landmarks, handed_label):
    tips = [4, 8, 12, 16, 20]
    lm = hand_landmarks.landmark
    fingers = []

    # Thumb direction depends on which hand it is (mirrored view already flipped)
    if handed_label == "Right":
        fingers.append(1 if lm[tips[0]].x < lm[tips[0] - 1].x else 0)
    else:
        fingers.append(1 if lm[tips[0]].x > lm[tips[0] - 1].x else 0)

    for tip_id in tips[1:]:
        fingers.append(1 if lm[tip_id].y < lm[tip_id - 2].y else 0)

    return fingers


while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), np.uint8)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    active_labels = set()

    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            # NOTE: because frame is flipped for a mirror view, MediaPipe's
            # Left/Right label is also mirrored, so swap it back to feel natural.
            raw_label = handedness.classification[0].label
            label = "Right" if raw_label == "Left" else "Left"
            active_labels.add(label)

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            fingers = fingers_up(hand_landmarks, label)
            index_tip = hand_landmarks.landmark[8]
            x, y = int(index_tip.x * w), int(index_tip.y * h)

            color = hand_color[label]

            # ---- Open palm = ERASE ----
            if fingers == [1, 1, 1, 1, 1]:
                palm = hand_landmarks.landmark[9]  # middle of palm
                px, py = int(palm.x * w), int(palm.y * h)
                cv2.circle(canvas, (px, py), ERASER_RADIUS, (0, 0, 0), cv2.FILLED)
                cv2.circle(frame, (px, py), ERASER_RADIUS, (0, 0, 0), 2)
                hand_prev_point[label] = (0, 0)

            # ---- Index only = DRAW / palette touch ----
            elif fingers[1] == 1 and fingers[2] == 0:
                touched_palette = False
                for name, pcolor, rect in get_palette_rects(w):
                    if point_in_rect(x, y, rect):
                        hand_color[label] = pcolor
                        touched_palette = True
                        cv2.rectangle(frame, rect[:2], rect[2:], (255, 255, 255), 3)
                        break

                if touched_palette:
                    hand_prev_point[label] = (0, 0)
                else:
                    prev_x, prev_y = hand_prev_point[label]
                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = x, y
                    cv2.line(canvas, (prev_x, prev_y), (x, y), color, BRUSH_THICKNESS)
                    hand_prev_point[label] = (x, y)
                    cv2.circle(frame, (x, y), 10, color, cv2.FILLED)

            # ---- Index + middle = MOVE ----
            elif fingers[1] == 1 and fingers[2] == 1:
                hand_prev_point[label] = (0, 0)
                cv2.circle(frame, (x, y), 10, (255, 255, 255), 2)

            else:
                hand_prev_point[label] = (0, 0)

    # Reset prev points for hands no longer visible
    for label in ["Left", "Right"]:
        if label not in active_labels:
            hand_prev_point[label] = (0, 0)

    # Merge canvas onto live frame
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray_canvas, 20, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, mask)
    frame = cv2.bitwise_or(frame, canvas)

    # ---------------- UI ----------------
    for name, pcolor, rect in get_palette_rects(w):
        x1, y1, x2, y2 = rect
        cv2.rectangle(frame, (x1, y1), (x2, y2), pcolor, cv2.FILLED)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 1)

    cv2.putText(frame, f"L:{hand_color['Left']}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hand_color['Left'], 2)
    cv2.putText(frame, f"R:{hand_color['Right']}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hand_color['Right'], 2)
    cv2.putText(frame, "Open palm = erase | Index = draw | Index+Middle = move",
                (20, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, "C:Clear all   Q:Quit",
                (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow("AI Air Drawing", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas = np.zeros((h, w, 3), np.uint8)

cap.release()
cv2.destroyAllWindows()