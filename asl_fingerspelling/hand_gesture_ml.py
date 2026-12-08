# hand_gesture_ml.py - MAIN PROGRAM. Reads ASL fingerspelling (letters A-Z) from the webcam and shows it as text.
# Pipeline per frame: camera -> hand landmarks -> 63 features -> trained model -> letter -> TextBuilder -> screen.
# Keys: SPACE = add space | BACKSPACE = delete last letter | C = clear | S = save to output.txt | Q or ESC = quit
# (letter keys work with Caps Lock on or off)

import os  # standard library: checks that the model file exists
import sys  # standard library: stops the program with a clear message
import cv2  # OpenCV: drawing the interface, showing the window and reading the keyboard
import joblib  # loads the model saved by train.py
import numpy as np  # used to pick the most probable letter

# shared helpers and settings: detector, per-frame detection, feature extraction, camera, drawing tools, constants
from features import (create_detector, detect, extract_features, open_camera, mp_hands, mp_draw,
                      MODEL_FILE, FEATURE_VERSION, REST_LABEL)
from text_builder import TextBuilder  # turns per-frame predictions into text

OUTPUT_FILE = "output.txt"                    # where the S key saves the text
MIN_CONFIDENCE = 0.6                          # predictions below 60% are ignored (avoids typing wrong letters)
WINDOW_NAME = "ASL Fingerspelling to Text"    # title of the window
FONT = cv2.FONT_HERSHEY_SIMPLEX               # font used for all texts on screen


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


def draw_interface(frame, letter, confidence, hand_present, builder):
    # Called ONCE PER FRAME, after the prediction, to draw everything the user sees on top of the camera image.
    h, w = frame.shape[:2]                      # frame height and width in pixels
    panel_top = h - 90                          # y position where the bottom text panel starts

    # --- live prediction (top-left): the letter the model currently sees ---
    if not hand_present:                        # no hand: show a dash
        shown_letter, color = "-", (150, 150, 150)
    elif letter is None:                        # hand present but model unsure (or relaxed hand): question mark
        shown_letter, color = "?", (0, 165, 255)
    else:                                       # confident prediction
        shown_letter, color = letter, (0, 220, 0)
    cv2.putText(frame, shown_letter, (20, 80), FONT, 2.5, color, 5)  # big letter
    if hand_present:                            # confidence is meaningful only when a hand is detected
        cv2.putText(frame, f"{confidence * 100:.0f}%", (20, 115), FONT, 0.8, color, 2)

    # --- bottom panel: semi-transparent dark background so the text stays readable ---
    overlay = frame.copy()                      # copy used to draw the opaque rectangle
    cv2.rectangle(overlay, (0, panel_top), (w, h), (35, 35, 35), -1)  # filled dark rectangle
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)             # blend 75% panel + 25% camera

    # --- the typed text, trimmed from the left when it is too long for the window ---
    text = builder.text + "_"                   # underscore acts as the cursor
    while len(text) > 1 and cv2.getTextSize(text, FONT, 1.0, 2)[0][0] > w - 30:
        text = text[1:]                         # drop the oldest character until the text fits
    cv2.putText(frame, text, (15, panel_top + 40), FONT, 1.0, (255, 255, 255), 2)

    # --- hold bar: fills while a letter is being held; the letter is typed when the bar is full ---
    cv2.rectangle(frame, (15, panel_top + 55), (w - 15, panel_top + 65), (80, 80, 80), -1)  # empty bar
    filled = int((w - 30) * builder.progress)   # width of the filled part
    cv2.rectangle(frame, (15, panel_top + 55), (15 + filled, panel_top + 65), (0, 200, 0), -1)

    # --- key reminder ---
    cv2.putText(frame, "SPACE space | BACKSPACE delete | C clear | S save | Q quit",
                (15, h - 8), FONT, 0.5, (200, 200, 200), 1)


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
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)  # draw the skeleton
            letter, confidence = predict_letter(model, extract_features(hand, frame_w, frame_h))  # read the sign

        builder.update(letter, hand_present)    # feed the result to the text logic (types, spaces, repeats)
        draw_interface(frame, letter, confidence, hand_present, builder)    # draw letter, text, bar, hints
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
