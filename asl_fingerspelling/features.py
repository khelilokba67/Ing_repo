# features.py - shared helpers and settings used by collect.py, train.py and hand_gesture_ml.py.
# Keeping detection, feature extraction and the shared settings in ONE place guarantees that the data you
# record, the model you train and the live program all use exactly the same definitions.

import os  # standard library: builds the data file path in a way that works on every operating system
import sys  # standard library: stops the program with a clear message when the camera cannot be opened
import math  # standard library: square root, used to measure the hand size reference
import cv2  # OpenCV: camera capture and the BGR -> RGB color conversion
import mediapipe as mp  # MediaPipe: provides the hand landmark detector (21 points per hand)

# Shortcut to MediaPipe's hand module (contains the Hands detector and the list of bone connections).
mp_hands = mp.solutions.hands
# Shortcut to MediaPipe's drawing helpers; the other scripts use it to draw the hand skeleton on screen.
mp_draw = mp.solutions.drawing_utils

'''---------------------------------------------------------------------------------------------------------'''
 # Shared settings (one place, so the three scripts can never disagree with each other)
'''---------------------------------------------------------------------------------------------------------'''
FEATURE_VERSION = 2                            # bumped whenever extract_features changes; stored inside model.pkl
FEATURE_COUNT = 63                             # 21 landmarks x 3 coordinates; train.py checks every csv row against it
REST_LABEL = "_"                               # label of the "no sign" class (relaxed hand, hand between two letters)
DATA_FILE = os.path.join("data", "samples_v2.csv")  # written by collect.py, read by train.py (v2 = new features)
MODEL_FILE = "model.pkl"                       # written by train.py, read by hand_gesture_ml.py
CAMERA_INDEX = 0                               # default camera; change to 1 if you have an external camera
FRAME_WIDTH = 640                              # requested capture width (smaller frames = higher frame rate)
FRAME_HEIGHT = 480                             # requested capture height


def open_camera():
    # Called ONCE at startup by collect.py and hand_gesture_ml.py.
    # Opens the camera and stops with a readable message if that fails (instead of a silent exit).
    cap = cv2.VideoCapture(CAMERA_INDEX)                 # try to open the camera chosen in CAMERA_INDEX
    if not cap.isOpened():                               # opening failed: camera busy, unplugged or wrong index
        sys.exit(f"Cannot open camera {CAMERA_INDEX}. Close other apps that use it, "
                 "or change CAMERA_INDEX in features.py.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)       # ask for a fixed width (the driver may choose another)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)     # ask for a fixed height
    return cap                                           # returned to main(), which reads frames from it


def create_detector():
    # Called ONCE at startup by collect.py and hand_gesture_ml.py.
    # Builds the MediaPipe hand detector and returns it, so detect() can reuse it for every frame.
    return mp_hands.Hands(
        static_image_mode=False,       # False = video mode: the hand is tracked between frames (faster, steadier)
        max_num_hands=1,               # one hand only: fingerspelling uses one hand and the model expects 63 values
        min_detection_confidence=0.6,  # minimum confidence needed to accept a NEW hand detection
        min_tracking_confidence=0.5,   # minimum confidence needed to keep following an already detected hand
    )


def detect(detector, frame_bgr):
    # Called ONCE PER CAMERA FRAME by collect.py and hand_gesture_ml.py.
    # Returns the 21 landmarks of the visible hand, or None when no hand is in the picture.
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)  # OpenCV frames are BGR, MediaPipe expects RGB
    result = detector.process(rgb)                    # runs the neural network; result holds the found landmarks
    if result.multi_hand_landmarks:                   # this list is None when no hand was found
        return result.multi_hand_landmarks[0]         # keep the first (and only) hand
    return None                                       # no hand: callers treat None as "nothing to read"


def extract_features(hand_landmarks, frame_width, frame_height):
    # Called each time a sample is recorded (collect.py) and each time a letter is predicted (hand_gesture_ml.py).
    # Turns the 21 landmarks into 63 numbers (21 points x 3 coordinates) that describe the hand SHAPE only:
    # position in the picture, distance from the camera and the frame's aspect ratio are removed.
    # frame_width / frame_height = size of the camera image in pixels (callers read it from frame.shape).
    points = hand_landmarks.landmark  # list of 21 landmarks; each has .x .y .z (x,y = fractions of the picture)
    pixels = []                       # the 21 points converted to pixel units (same unit on every axis)
    for p in points:                  # go through every landmark
        # MediaPipe gives x as a fraction of the WIDTH and y as a fraction of the HEIGHT, so the two axes have
        # different units. Multiplying by the real size puts them in the same unit (pixels); z uses the x scale.
        pixels.append((p.x * frame_width, p.y * frame_height, p.z * frame_width))
    wrist = pixels[0]                 # landmark 0 is the wrist; it becomes the origin (0, 0, 0)
    coords = []                       # will hold the 21 points expressed relative to the wrist
    for x, y, z in pixels:            # go through every converted point
        # subtracting the wrist removes the hand's position in the frame (translation)
        coords.append((x - wrist[0], y - wrist[1], z - wrist[2]))
    # Size reference = distance from the wrist (0) to the base of the middle finger (9), a bone that keeps the same
    # length whether the fingers are open or curled.
    mx, my, mz = coords[9]            # landmark 9 relative to the wrist
    scale = math.sqrt(mx * mx + my * my + mz * mz)  # 3D length of that bone
    if scale < 1e-6:                  # safety: avoids a division by zero if the two points coincide
        scale = 1.0
    features = []                     # final flat list of 63 numbers
    for c in coords:                  # for each of the 21 relative points
        for v in c:                   # for x, then y, then z
            features.append(v / scale)  # divide by the bone length: a near hand and a far hand look alike
    return features                   # the orientation is kept on purpose: it helps separate similar letters
