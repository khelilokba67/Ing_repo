# hand_gesture_ml.py - MAIN PROGRAM (single-file version: the interface code from ui.py is included below).
# Reads ASL fingerspelling (letters A-Z) from the webcam and shows it as text.
# Pipeline per frame: camera -> hand landmarks -> 63 features -> trained model -> letter -> TextBuilder -> screen.
# Keys: SPACE = add space | BACKSPACE = delete last letter | C = clear | S = save to output.txt | Q or ESC = quit
# (letter keys work with Caps Lock on or off)
# Needs features.py, text_builder.py and model.pkl in the same folder. ui.py is NOT needed with this file.

import os  # standard library: checks that the model file exists
import sys  # standard library: stops the program with a clear message
import time  # standard library: clock used for the blinking text cursor
import cv2  # OpenCV: drawing the interface, showing the window and reading the keyboard
import joblib  # loads the model saved by train.py
import numpy as np  # picks the most probable letter and builds the masks of rounded shapes

# shared helpers and settings: detector, per-frame detection, feature extraction, camera, constants
from features import (create_detector, detect, extract_features, open_camera,
                      MODEL_FILE, FEATURE_VERSION, REST_LABEL)
from text_builder import TextBuilder  # turns per-frame predictions into text

# =========================================================================================================
# INTERFACE (drawing code: colored hand skeleton, letter card, text bar, hold bar, key hints)
# Every size is multiplied by a scale factor (window width / 640). Colors are BGR tuples (OpenCV order).
# =========================================================================================================
FONT = cv2.FONT_HERSHEY_DUPLEX      # smoother and bolder than the default font, used for all texts
AA = cv2.LINE_AA                    # anti-aliased drawing: smooth edges instead of staircase pixels

# ---------------------------------------------------------------------------------------------------------
# Color palette (BGR)
# ---------------------------------------------------------------------------------------------------------
COLOR_OK = (120, 225, 70)           # fresh green: the model is confident about the letter
COLOR_UNSURE = (0, 180, 255)        # amber: a hand is visible but the model is not sure
COLOR_NONE = (160, 160, 160)        # gray: no hand in the picture
COLOR_PANEL = (28, 24, 22)          # very dark blue-gray used for the cards and the bottom panel
COLOR_PANEL_EDGE = (75, 68, 62)     # thin lighter border that separates a card from the camera image
COLOR_TEXT = (255, 255, 255)        # main text
COLOR_MUTED = (175, 170, 165)       # secondary text (labels, hints)
COLOR_ACCENT = (255, 190, 60)       # light blue accent (text cursor, key chips)

# One color per finger, so the user sees at a glance which finger the program is following.
FINGER_COLORS = {
    "thumb": (60, 140, 255),        # orange
    "index": (90, 225, 80),         # green
    "middle": (255, 200, 40),       # sky blue
    "ring": (255, 100, 175),        # violet
    "pinky": (120, 90, 255),        # pink-red
}
PALM_COLOR = (225, 225, 225)        # light gray for the palm outline

# Landmark numbers (MediaPipe order) of every finger, from the base joint to the tip.
FINGERS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
# Palm outline: wrist to the base of the thumb, then across the base of every finger and back to the wrist.
PALM_LINES = ((0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17))
FINGERTIPS = (4, 8, 12, 16, 20)     # landmark numbers of the five fingertips (drawn larger)

# Keys shown at the bottom of the screen: (key name, what it does).
KEY_HINTS = (("SPACE", "space"), ("BKSP", "delete"), ("C", "clear"), ("S", "save"), ("Q", "quit"))


# ---------------------------------------------------------------------------------------------------------
# Small drawing helpers
# ---------------------------------------------------------------------------------------------------------
def _scale(frame):
    # Called by every drawing function.
    # Returns the size factor: 1.0 for a 640 pixel wide window, 2.0 for 1280, and so on.
    return frame.shape[1] / 640.0


def _px(value, s):
    # Called whenever a size in "design pixels" must become real pixels.
    # Converts a size designed for a 640 wide window to the real window and never returns less than 1.
    return max(1, int(round(value * s)))


def _state_color(hand_present, letter):
    # Called by the draw functions that must agree on one color (letter card, hand box, hold bar).
    # Gray = no hand, amber = unsure, green = confident letter.
    if not hand_present:
        return COLOR_NONE
    return COLOR_UNSURE if letter is None else COLOR_OK


def _rounded_mask(shape, p1, p2, radius):
    # Called by _panel() to build the filled shape of a rectangle with round corners.
    # Returns a one-channel image: 255 inside the shape, 0 outside (only the needed region is created).
    w, h = p2[0] - p1[0], p2[1] - p1[1]                 # size of the rectangle
    radius = max(0, min(radius, w // 2, h // 2))        # a radius bigger than half the size would break the shape
    mask = np.zeros((h, w), np.uint8)                   # empty mask, same size as the rectangle
    cv2.rectangle(mask, (radius, 0), (w - radius, h), 255, -1)       # central vertical block
    cv2.rectangle(mask, (0, radius), (w, h - radius), 255, -1)       # central horizontal block
    for cx, cy in ((radius, radius), (w - radius, radius), (radius, h - radius), (w - radius, h - radius)):
        cv2.circle(mask, (cx, cy), radius, 255, -1, AA)  # the four round corners
    return mask


def _panel(frame, p1, p2, radius, color=COLOR_PANEL, alpha=0.78, edge=COLOR_PANEL_EDGE):
    # Called to draw every card (letter card, bottom panel, key chips).
    # Draws a semi-transparent rounded rectangle: the camera image stays visible but the text on top stays readable.
    h, w = frame.shape[:2]
    x1, y1 = max(0, p1[0]), max(0, p1[1])               # keep the rectangle inside the picture
    x2, y2 = min(w, p2[0]), min(h, p2[1])
    if x2 - x1 < 2 or y2 - y1 < 2:                      # nothing visible: nothing to draw
        return
    mask = _rounded_mask(frame.shape, (x1, y1), (x2, y2), radius) > 0   # True inside the rounded shape
    roi = frame[y1:y2, x1:x2]                           # the region under the card (a view, not a copy)
    blended = (roi.astype(np.float32) * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)
    roi[mask] = blended[mask]                           # replace only the pixels inside the rounded shape
    if edge is not None:                                # thin border: finds the outline of the mask and draws it
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(roi, contours, -1, edge, 1, AA)


def _text(frame, text, org, scale, color, thickness=1, shadow=True):
    # Called for every text on screen.
    # Draws the text with a soft dark shadow so it stays readable on a bright or busy camera image.
    if shadow:
        cv2.putText(frame, text, (org[0] + 1, org[1] + 2), FONT, scale, (0, 0, 0), thickness + 1, AA)
    cv2.putText(frame, text, org, FONT, scale, color, thickness, AA)


def _text_width(text, scale, thickness=1):
    # Called when text must be centered, trimmed or placed next to another element.
    # Returns the width of the text in pixels.
    return cv2.getTextSize(text, FONT, scale, thickness)[0][0]


def _centered(frame, text, center, scale, color, thickness=1, shadow=True):
    # Called to put one text in the middle of a card (the big letter, the percentage).
    # center = (x, y) of the middle of the text.
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    _text(frame, text, (int(center[0] - tw / 2), int(center[1] + th / 2)), scale, color, thickness, shadow)


def _bar(frame, p1, p2, fraction, color, track=(70, 64, 60)):
    # Called for the hold bar and the confidence bar.
    # Draws a rounded track with a rounded fill; fraction = 0.0 (empty) to 1.0 (full).
    height = p2[1] - p1[1]
    radius = height // 2
    _panel(frame, p1, p2, radius, color=track, alpha=1.0, edge=None)     # empty track
    fraction = max(0.0, min(1.0, fraction))
    fill_w = int((p2[0] - p1[0]) * fraction)
    if fill_w >= height:                                # the fill is only drawn when it is wider than a full cap
        _panel(frame, p1, (p1[0] + fill_w, p2[1]), radius, color=color, alpha=1.0, edge=None)
    elif fill_w > 0:                                    # a very short fill is drawn as a small round dot
        cv2.circle(frame, (p1[0] + radius, p1[1] + radius), min(radius, max(1, fill_w // 2)), color, -1, AA)


# ---------------------------------------------------------------------------------------------------------
# The hand
# ---------------------------------------------------------------------------------------------------------
def _hand_points(hand, w, h):
    # Called by draw_hand().
    # Converts the 21 landmarks (fractions of the picture) to pixel positions.
    return [(int(p.x * w), int(p.y * h)) for p in hand.landmark]


def _draw_corners(frame, box, color, s):
    # Called by draw_hand().
    # Draws four corner brackets around the hand instead of a full rectangle: clean and not distracting.
    x1, y1, x2, y2 = box
    length = _px(22, s)                                 # length of every bracket arm
    t = _px(3, s)                                       # thickness of the brackets
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(frame, (cx, cy), (cx + dx * length, cy), color, t, AA)     # horizontal arm
        cv2.line(frame, (cx, cy), (cx, cy + dy * length), color, t, AA)     # vertical arm


def draw_hand(frame, hand, letter=None, hand_present=True):
    # Called ONCE PER FRAME by hand_gesture_ml.py when a hand is visible (replaces mp_draw.draw_landmarks).
    # Draws a glowing, color-coded skeleton (one color per finger), round joints, bigger fingertips and
    # corner brackets that take the color of the prediction (green = sure, amber = unsure).
    h, w = frame.shape[:2]
    s = _scale(frame)
    pts = _hand_points(hand, w, h)                      # 21 pixel positions
    bone = _px(4, s)                                    # thickness of a finger bone
    palm = _px(2, s)                                    # thickness of the palm outline

    # 1) soft glow under the skeleton: thick lines on a copy, blended with low opacity
    glow = frame.copy()
    for name, ids in FINGERS.items():
        for a, b in zip(ids, ids[1:]):
            cv2.line(glow, pts[a], pts[b], FINGER_COLORS[name], bone + _px(8, s), AA)
    cv2.addWeighted(glow, 0.28, frame, 0.72, 0, frame)

    # 2) palm outline (thin and light, so the fingers stand out)
    for a, b in PALM_LINES:
        cv2.line(frame, pts[a], pts[b], PALM_COLOR, palm, AA)
    # 3) the five fingers, each in its own color
    for name, ids in FINGERS.items():
        color = FINGER_COLORS[name]
        for a, b in zip(ids, ids[1:]):
            cv2.line(frame, pts[a], pts[b], color, bone, AA)
    # 4) joints: a dark ring + a colored dot; fingertips are bigger with a white center
    for name, ids in FINGERS.items():
        color = FINGER_COLORS[name]
        for i in ids:
            tip = i in FINGERTIPS
            r = _px(7 if tip else 5, s)
            cv2.circle(frame, pts[i], r + 1, (20, 20, 20), -1, AA)      # dark outline
            cv2.circle(frame, pts[i], r, color, -1, AA)                 # colored dot
            if tip:
                cv2.circle(frame, pts[i], max(1, r // 2), (255, 255, 255), -1, AA)
    cv2.circle(frame, pts[0], _px(7, s), (20, 20, 20), -1, AA)           # the wrist
    cv2.circle(frame, pts[0], _px(5, s), PALM_COLOR, -1, AA)

    # 5) corner brackets around the hand, colored by the prediction state
    pad = _px(18, s)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    box = (max(2, min(xs) - pad), max(2, min(ys) - pad), min(w - 3, max(xs) + pad), min(h - 3, max(ys) + pad))
    color = _state_color(hand_present, letter)
    _draw_corners(frame, box, color, s)

    # 6) small tag with the letter on the top edge of the box (only when the model is sure)
    if letter is not None:
        tag_w, tag_h = _px(34, s), _px(30, s)
        tx = box[0]
        ty = max(2, box[1] - tag_h - _px(6, s))
        _panel(frame, (tx, ty), (tx + tag_w, ty + tag_h), _px(8, s), color=color, alpha=0.95, edge=None)
        _centered(frame, letter, (tx + tag_w // 2, ty + tag_h // 2), 0.8 * s, (25, 25, 25), max(1, _px(2, s)), False)


# ---------------------------------------------------------------------------------------------------------
# The interface around the hand
# ---------------------------------------------------------------------------------------------------------
def _draw_letter_card(frame, letter, confidence, hand_present, s):
    # Called by draw_interface().
    # Top-left card: the big letter the model sees, a confidence bar with its percentage and a short status.
    color = _state_color(hand_present, letter)
    x, y = _px(14, s), _px(14, s)
    cw, ch = _px(128, s), _px(160, s)
    _panel(frame, (x, y), (x + cw, y + ch), _px(16, s))
    cv2.rectangle(frame, (x + _px(10, s), y + _px(6, s)), (x + cw - _px(10, s), y + _px(9, s)), color, -1)  # colored top line

    if not hand_present:
        shown, status = None, "NO HAND"                 # no big glyph: a calm dash is drawn below instead
    elif letter is None:
        shown, status = "?", "NOT SURE"
    else:
        shown, status = letter, "SIGN FOUND"
    if shown is None:                                   # no hand: a short rounded dash instead of a heavy "-" glyph
        mid = (x + cw // 2, y + _px(58, s))
        cv2.line(frame, (mid[0] - _px(18, s), mid[1]), (mid[0] + _px(18, s), mid[1]), color, _px(5, s), AA)
    else:
        _centered(frame, shown, (x + cw // 2, y + _px(56, s)), 3.2 * s, color, max(1, _px(4, s)))   # the big letter
    _centered(frame, status, (x + cw // 2, y + _px(113, s)), 0.5 * s, COLOR_MUTED, 1, False)       # status word

    bar_y = y + _px(130, s)
    shown_conf = confidence if hand_present else 0.0
    _bar(frame, (x + _px(12, s), bar_y), (x + cw - _px(52, s), bar_y + _px(10, s)), shown_conf, color)
    pct = f"{shown_conf * 100:.0f}%" if hand_present else "--"
    _text(frame, pct, (x + cw - _px(44, s), bar_y + _px(10, s)), 0.5 * s, COLOR_TEXT, 1, False)


def _fit_text(text, scale, max_width):
    # Called by _draw_text_bar().
    # Drops the oldest characters (and adds "...") until the text fits inside the bar; the newest letters stay visible.
    if _text_width(text, scale, 2) <= max_width:
        return text
    while len(text) > 1 and _text_width("..." + text, scale, 2) > max_width:
        text = text[1:]
    return "..." + text


def _draw_text_bar(frame, builder, s):
    # Called by draw_interface().
    # Bottom panel: the typed text with a blinking cursor, then the hold bar, then the key hints.
    h, w = frame.shape[:2]
    margin = _px(14, s)
    top = h - _px(132, s)
    _panel(frame, (margin, top), (w - margin, h - margin), _px(18, s), alpha=0.82)

    inner_l, inner_r = margin + _px(16, s), w - margin - _px(16, s)
    _text(frame, "TEXT", (inner_l, top + _px(24, s)), 0.45 * s, COLOR_MUTED, 1, False)       # small label
    count = f"{len(builder.text)} char" + ("" if len(builder.text) == 1 else "s")
    _text(frame, count, (inner_r - _text_width(count, 0.45 * s), top + _px(24, s)), 0.45 * s, COLOR_MUTED, 1, False)

    # typed text (trimmed from the left when too long) and a cursor that blinks twice per second
    scale = 0.95 * s
    text = _fit_text(builder.text, scale, inner_r - inner_l - _px(14, s))
    base_y = top + _px(56, s)
    if text:
        _text(frame, text, (inner_l, base_y), scale, COLOR_TEXT, max(1, _px(2, s)))
    cursor_x = inner_l + (_text_width(text, scale, max(1, _px(2, s))) if text else 0) + _px(4, s)
    if int(time.monotonic() * 2) % 2 == 0:              # visible half of the time = blinking
        cv2.rectangle(frame, (cursor_x, base_y - _px(24, s)), (cursor_x + _px(3, s), base_y + _px(6, s)), COLOR_ACCENT, -1)
    if not builder.text:                                # empty text: a hint so the bar does not look broken
        _text(frame, "Sign a letter and hold it...", (cursor_x + _px(12, s), base_y), 0.7 * s, COLOR_MUTED, 1, False)

    # hold bar: it fills while a letter is held; the letter is typed when it is full
    progress = builder.progress
    bar_y = top + _px(70, s)
    bar_color = COLOR_OK if progress < 0.98 else (255, 255, 255)
    _bar(frame, (inner_l, bar_y), (inner_r, bar_y + _px(8, s)), progress, bar_color)

    # key hints: one small "chip" per key, followed by what it does
    x = inner_l
    y = h - margin - _px(14, s)
    for key, action in KEY_HINTS:
        kw = _text_width(key, 0.42 * s) + _px(14, s)
        _panel(frame, (x, y - _px(15, s)), (x + kw, y + _px(6, s)), _px(5, s), color=(60, 54, 50), alpha=1.0, edge=COLOR_ACCENT)
        _text(frame, key, (x + _px(7, s), y), 0.42 * s, COLOR_TEXT, 1, False)
        x += kw + _px(6, s)
        _text(frame, action, (x, y), 0.42 * s, COLOR_MUTED, 1, False)
        x += _text_width(action, 0.42 * s) + _px(16, s)


def draw_interface(frame, letter, confidence, hand_present, builder):
    # Called ONCE PER FRAME by hand_gesture_ml.py, after the prediction and after draw_hand().
    # Draws the letter card (top-left) and the text bar with hold bar and key hints (bottom).
    s = _scale(frame)
    _draw_letter_card(frame, letter, confidence, hand_present, s)
    _draw_text_bar(frame, builder, s)

# =========================================================================================================
# MAIN PROGRAM
# =========================================================================================================
OUTPUT_FILE = "output.txt"                    # where the S key saves the text
MIN_CONFIDENCE = 0.6                          # predictions below 60% are ignored (avoids typing wrong letters)
WINDOW_NAME = "ASL Fingerspelling to Text"    # title of the window


def load_model():
    # Called ONCE at startup.
    # Loads model.pkl and refuses a model made with an older feature definition (it would give wrong letters).
    if not os.path.exists(MODEL_FILE):          # the model must be trained first
        sys.exit("model.pkl not found. Run collect.py, then train.py, first.")
    saved = joblib.load(MODEL_FILE)             # a dictionary written by train.py (an old model is a bare classifier)
    if not isinstance(saved, dict) or saved.get("feature_version") != FEATURE_VERSION:
        sys.exit("model.pkl comes from an older version. Delete it, record new samples with collect.py "
                 "and run train.py again.")
    return saved["model"]                       # the trained classifier, returned to main()


def predict_letter(model, features):
    # Called ONCE PER FRAME while a hand is visible.
    # Returns (letter, confidence); the letter is None when the model is not confident enough or sees "no sign".
    probs = model.predict_proba([features])[0]  # probability of every label, in the order of model.classes_
    best = int(np.argmax(probs))                # index of the most probable label
    confidence = float(probs[best])             # its probability (0.0 to 1.0)
    label = str(model.classes_[best])           # the label as a normal string
    if confidence < MIN_CONFIDENCE or label == REST_LABEL:  # too uncertain, or the model sees a relaxed hand
        return None, confidence                 # better to type nothing than a wrong letter
    return label, confidence                    # the letter, and how sure the model is


def main():
    # Entry point: loads the model, then runs the camera loop until the user quits.
    model = load_model()                        # the trained classifier (stops with a message if unusable)
    detector = create_detector()                # MediaPipe hand detector
    builder = TextBuilder()                     # holds the typed text and the hold/repeat logic
    cap = open_camera()                         # camera (stops with a clear message if it cannot be opened)

    while True:                                 # one loop turn = one camera frame
        ok, frame = cap.read()                  # ok is False if the camera gave no image
        if not ok:                              # camera problem: stop instead of crashing
            print("The camera stopped giving images.")
            break
        frame = cv2.flip(frame, 1)              # mirror the image (must match what collect.py used)
        frame_h, frame_w = frame.shape[:2]      # real image size, needed to convert landmarks to pixels
        hand = detect(detector, frame)          # landmarks of the hand, or None
        hand_present = hand is not None         # simple True/False used below

        letter, confidence = None, 0.0          # defaults when no hand is visible
        if hand_present:                        # a hand is visible
            letter, confidence = predict_letter(model, extract_features(hand, frame_w, frame_h))  # read the sign
            draw_hand(frame, hand, letter, hand_present)  # colored skeleton + corner brackets

        builder.update(letter, hand_present)    # feed the result to the text logic (types, spaces, repeats)
        draw_interface(frame, letter, confidence, hand_present, builder)    # letter card, text bar, hold bar, key hints
        cv2.imshow(WINDOW_NAME, frame)          # show the final image (must be called before waitKey)

        key = cv2.waitKey(1) & 0xFF             # key pressed during this frame (255 when none)
        char = chr(key).lower() if key < 128 else ""  # the key as a lowercase character, so Caps Lock changes nothing
        if key == 27 or char == "q":            # ESC or Q: quit
            break
        elif key == 32:                         # SPACE key
            builder.add_space()
        elif key in (8, 127):                   # BACKSPACE (8 on Windows, 127 on some Linux terminals)
            builder.backspace()
        elif char == "c":                       # C key
            builder.clear()
        elif char == "s" and builder.text.strip():  # S key: append the current text as a new line (if not empty)
            with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
                f.write(builder.text.strip() + "\n")

    cap.release()                               # free the camera
    detector.close()                            # free the MediaPipe detector
    cv2.destroyAllWindows()                     # close the window
    print("Final text:", builder.text)          # the text is also printed so it is never lost


if __name__ == "__main__":  # run main() only when the file is executed directly
    main()
