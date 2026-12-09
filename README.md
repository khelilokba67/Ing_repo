# ASL Fingerspelling to Text

Real-time recognition of American Sign Language (ASL) fingerspelling from a webcam. Sign letters A–Z in front of the camera and watch them typed on screen as text.

![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-hand%20landmarks-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-green)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-red)

The system is deliberately small and fully inspectable: **MediaPipe** finds 21 hand landmarks, a **Random Forest** classifies the hand shape into a letter, and a **time-based voting layer** decides when a letter counts as typed. You record your own training data, so the model adapts to your hand, camera and lighting.

---

## Table of Contents

1. [Features](#features)
2. [How It Works](#how-it-works)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Recording Good Data](#recording-good-data)
6. [Controls](#controls)
7. [Project Structure](#project-structure)
8. [Technical Details](#technical-details)
9. [Configuration](#configuration)
10. [Known Limitations](#known-limitations)
11. [Use Cases](#use-cases)
12. [Contributing](#contributing)
13. [License](#license)

---

## Features

- **Live webcam recognition** of the 26 fingerspelling letters, shown as a big letter, a confidence percentage and a running text line.
- **Position, distance and aspect-ratio invariant** features (landmarks are normalized by a fixed bone length).
- **Left- and right-hand support** through mirror augmentation of the training data.
- **REST class** that teaches the model what "no sign" looks like, so transition poses are not typed as letters.
- **Robust typing logic**: 80 % voting over a 0.6 s window, so a few wrong or missing frames no longer cancel a letter.
- **Double letters** (e.g. `HELLO`) without having to remove the hand from the picture.
- **Automatic word breaks** when the hand leaves the frame for 1.5 s.
- **Honest accuracy estimate**: the train/test split follows recording order with a gap, avoiding the inflated scores caused by near-identical consecutive frames.
- **Frame-rate independent**: every delay is measured in seconds, not frames.
- **Safe model loading**: `model.pkl` stores a feature version and is refused if outdated.

---

## How It Works

```mermaid
flowchart LR
    A[Webcam frame] --> B[MediaPipe Hands<br/>21 landmarks]
    B --> C[Feature extraction<br/>63 normalized numbers]
    C --> D[Random Forest<br/>letter + confidence]
    D --> E[TextBuilder<br/>voting, hold, release, space]
    E --> F[On-screen text]
```

Per frame, the pipeline is:

1. **Capture** a frame (mirrored, 640×480 by default).
2. **Detect** one hand and obtain its 21 landmarks.
3. **Extract** a 63-dimensional, normalized feature vector.
4. **Classify** the vector; predictions below 60 % confidence, or predicted as REST, yield no letter.
5. **Vote**: the `TextBuilder` types a letter only when it fills at least 80 % of the frames in the last 0.6 s.

---

## Installation

**Requirements:** Python 3.10, 3.11 or 3.12, and a webcam.

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# Make sure only ONE OpenCV package is installed
pip uninstall -y opencv-python opencv-contrib-python

pip install -r requirements.txt
```

> **Why `opencv-contrib-python` and not `opencv-python`?**
> MediaPipe depends on `opencv-contrib-python`; having both packages installed makes them overwrite each other. OpenCV 5 requires NumPy 2 while MediaPipe requires NumPy < 2, so `requirements.txt` pins OpenCV below version 5.

| Dependency | Version |
|---|---|
| `opencv-contrib-python` | `>=4.8,<5` |
| `mediapipe` | `>=0.10.14,<=0.10.21` |
| `numpy` | `<2` |
| `scikit-learn` | latest (also provides `joblib`) |

---

## Quick Start

The scripts are meant to be run in this order:

```bash
python collect.py          # 1. record labelled samples  -> data/samples_v2.csv
python train.py            # 2. train and evaluate       -> model.pkl
python hand_gesture_ml.py  # 3. run the live recognizer
```

No pre-trained model is shipped: **you record your own data first**. This takes a few minutes and is what makes the recognizer accurate for your setup.

### Step 1 – Collect (`collect.py`)

Make a sign, then press the matching letter key. One key press records one sample; **hold the key** to record many samples quickly. Press `SPACE` to record the REST class and `ESC` to quit. Samples are appended, so you can stop and resume at any time.

### Step 2 – Train (`train.py`)

Prints the accuracy on unseen samples, the five most confused letter pairs, and saves `model.pkl`. Re-run it every time you add or fix samples.

### Step 3 – Run (`hand_gesture_ml.py`)

Opens the live window. Hold each sign steadily until the hold bar fills and the letter is typed.

---

## Recording Good Data

Data quality decides accuracy.

- **At least 100 samples per letter**, recorded in **2 or 3 separate rounds**. Change hand angle and camera distance between rounds. The test score uses the *end* of each recording, so separate rounds give a meaningful score.
- **Record REST**: relax your hand, or move it between two letters, and hold `SPACE`. Without this class, transition poses may be typed as letters.
- **J and Z** are motion letters in real ASL, and a single-frame classifier cannot see motion. Record each as a **static pose of your choice** that differs from I, D and G, and use it consistently.
- After training, read the **"Most confused"** list: those are the letters to re-record or sign more distinctly.
- Data from versions with a different feature definition cannot be reused. The current file is `data/samples_v2.csv`; delete any old `model.pkl`.

---

## Controls

| Key | Action |
|---|---|
| `SPACE` | Insert a space |
| `BACKSPACE` | Delete the last character |
| `C` | Clear all text |
| `S` | Append the current text as a new line to `output.txt` |
| `Q` / `ESC` | Quit |

Keys are case-insensitive (Caps Lock does not matter). In `collect.py`, letter keys record samples, `SPACE` records REST and `ESC` quits.

---

## Project Structure

```
.
├── features.py          # Shared settings, camera, detector, feature extraction
├── collect.py           # Records labelled samples to data/samples_v2.csv
├── train.py             # Trains the classifier, reports accuracy, saves model.pkl
├── text_builder.py      # Converts per-frame predictions into typed text
├── hand_gesture_ml.py   # Main live application
├── requirements.txt
└── data/                # Created on first run (samples_v2.csv)
```

`features.py` is the single source of truth for detection, feature definitions and shared settings, so the data you record, the model you train and the live program can never disagree.

---

## Technical Details

### Feature extraction

For each of the 21 landmarks, MediaPipe returns normalized coordinates $(x_i, y_i, z_i)$. With frame width $W$ and height $H$:

1. **Convert to pixels** (same unit on every axis): $p_i = (x_i W,\; y_i H,\; z_i W)$
2. **Remove translation** using the wrist (landmark 0): $q_i = p_i - p_0$
3. **Remove scale** using the wrist-to-middle-finger-base bone (landmark 9): $s = \lVert q_9 \rVert$
4. **Flatten**: $f = (q_0/s,\; q_1/s,\; \dots,\; q_{20}/s) \in \mathbb{R}^{63}$

The wrist-to-middle-base bone keeps the same length whether fingers are open or curled, unlike a max-coordinate scale. Orientation is intentionally preserved because it helps separate similar letters.

### Classifier

- `RandomForestClassifier` with 200 trees, `class_weight="balanced"`, fixed seed (`random_state=42`).
- **Mirror augmentation**: every sample is duplicated with all x-values negated, so the model also reads the opposite hand.
- **Evaluation split**: for each label, the first portion of the recording trains, the last 20 % tests, and 15 samples (at most) are dropped in between so neighbouring frames never leak across the split. The final model is then retrained on all data.
- A label with fewer than 30 samples stops training with an error.

### Typing logic (`TextBuilder`)

| Rule | Behaviour |
|---|---|
| **Type** | A letter is typed when it holds ≥ 80 % of the frames in the last 0.6 s (minimum 5 frames) |
| **Lock** | A typed letter cannot be typed again until released |
| **Release (sign change)** | The typed letter fills < 30 % of the last 0.35 s of frames |
| **Release (absence)** | The hand is absent for ≥ 0.35 s (dropouts shorter than this are ignored) |
| **Space** | The hand is absent for ≥ 1.5 s, inserted once per absence |

---

## Configuration

| File | Setting | Purpose |
|---|---|---|
| `features.py` | `CAMERA_INDEX` | Which camera to use (try `1` for an external camera) |
| `features.py` | `FRAME_WIDTH`, `FRAME_HEIGHT` | Requested capture resolution |
| `text_builder.py` | `HOLD_SECONDS` | How long a letter must be held (also the voting window) |
| `text_builder.py` | `AGREEMENT` | Required share of agreeing frames (default 0.8) |
| `text_builder.py` | `SPACE_SECONDS` | Hand-absence time that inserts a space |
| `hand_gesture_ml.py` | `MIN_CONFIDENCE` | Minimum classifier confidence (default 0.6) |
| `train.py` | `MIN_PER_LETTER`, `MIRROR_AUGMENT` | Minimum samples per label; toggle mirror augmentation |

---

## Known Limitations

- **J and Z** use static stand-ins; recognizing real motion requires a sequence model.
- **M, N, T, S, A, E** are the hardest letters: they differ mainly by the thumb hidden behind the fingers, where MediaPipe's landmarks are least reliable. Record them with extra care and variety.
- **One hand only**, and **single-frame classification** (no temporal model).
- Accuracy depends on your own recordings; there is no universal pre-trained model.

---

## Use Cases

- Reading a signed word or sentence as typed text (practice, demos, accessibility prototypes).
- Checking your own fingerspelling: the letter and percentage show how clearly a sign is recognized.
- A base for course projects: swap the classifier, add word prediction, or change the UI without touching the camera code.

---

## Contributing

Issues and pull requests are welcome. Ideas that fit the project well:

- A sequence model (e.g. LSTM or 1D-CNN over landmark windows) for real J and Z.
- Alternative classifiers (SVM, small neural network) behind `new_model()` in `train.py`.
- Word suggestion or autocorrect on top of `TextBuilder`.
- Unit tests for `TextBuilder` (its `update()` accepts a fake `now`, which makes it easy to test deterministically).

---

## License

Add your chosen license here (for example MIT) and include a `LICENSE` file in the repository.

---

## Acknowledgements

- [MediaPipe Hands](https://developers.google.com/mediapipe) for hand landmark detection.
- [scikit-learn](https://scikit-learn.org/) and [OpenCV](https://opencv.org/).
