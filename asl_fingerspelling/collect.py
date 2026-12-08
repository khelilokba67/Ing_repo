
import csv
import os  # standard library: creates the data folder and checks if the file exists
import cv2  # OpenCV: drawing text, showing the window and reading the keyboard

# shared helpers and settings: detector, per-frame detection, feature extraction, camera, file name, REST label
from features import (create_detector, detect, extract_features, open_camera,
                      mp_hands, mp_draw, DATA_FILE, REST_LABEL)


def show_name(label):
    # Called whenever a label is printed on screen or in the console.
    # Returns a readable name: the REST label is shown as the word REST, letters are shown as they are.
    return "REST" if label == REST_LABEL else label


def load_counts():
    # Called ONCE at startup.
    # Counts how many samples each label already has, so the on-screen counters continue where you stopped.
    counts = {}                                   # label -> number of samples
    if os.path.exists(DATA_FILE):                 # only if a previous session saved something
        with open(DATA_FILE, newline="") as f:    # open the file for reading
            for row in csv.reader(f):             # each row is one sample
                if row:                           # ignore blank lines
                    counts[row[0]] = counts.get(row[0], 0) + 1  # first column is the label
    return counts                                 # returned to main() as the live counters


def main():
    # Entry point: runs the camera loop until ESC is pressed.
    os.makedirs("data", exist_ok=True)            # create the data folder if it does not exist yet
    counts = load_counts()                        # samples per label (kept up to date while recording)
    last_label = ""                               # last label recorded, shown on screen as feedback
    detector = create_detector()                  # MediaPipe hand detector, created once
    cap = open_camera()                           # camera (stops with a clear message if it cannot be opened)

    with open(DATA_FILE, "a", newline="") as f:   # "a" = append, so old samples are never erased
        writer = csv.writer(f)                    # writes one list as one csv row
        while True:                               # one loop turn = one camera frame
            ok, frame = cap.read()                # ok is False if the camera gave no image
            if not ok:                            # camera problem: stop instead of crashing
                print("The camera stopped giving images.")
                break
            frame = cv2.flip(frame, 1)            # mirror the image so it behaves like a mirror
            frame_h, frame_w = frame.shape[:2]    # real image size, needed to convert landmarks to pixels
            hand = detect(detector, frame)        # landmarks of the hand, or None

            if hand is not None:                  # a hand is visible
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)  # draw the skeleton

            # status text: hand found or not, last recorded label and its counter, total samples
            status = "Hand: OK" if hand is not None else "Hand: not found"
            total = sum(counts.values())          # total samples over all labels
            last_info = f"{show_name(last_label)}: {counts.get(last_label, 0)}" if last_label else "-"
            cv2.putText(frame, f"{status} | Last: {last_info} | Total: {total}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)           # line 1
            cv2.putText(frame, "Press a letter key to record it | SPACE = rest (no sign) | ESC = quit",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)  # line 2: reminder
            cv2.imshow("Collect ASL samples", frame)  # show the frame (must be called before waitKey)

            key = cv2.waitKey(1) & 0xFF           # key pressed during this frame (255 when none)
            if key == 27:                         # ESC code: leave the loop
                break
            label = None                          # label to record on this frame, if any
            if 97 <= key <= 122:                  # lowercase a-z
                label = chr(key - 32)             # convert to uppercase (97 -> 'a', 'a' - 32 = 'A')
            elif 65 <= key <= 90:                 # uppercase A-Z (caps lock on)
                label = chr(key)                  # already uppercase
            elif key == 32:                       # SPACE: the REST class (relaxed hand, between two letters)
                label = REST_LABEL
            if label and hand is not None:        # record only when a key AND a hand are present
                writer.writerow([label] + extract_features(hand, frame_w, frame_h))  # label + 63 numbers
                f.flush()                         # write to disk immediately so nothing is lost on a crash
                counts[label] = counts.get(label, 0) + 1            # update the counter for that label
                last_label = label                # remember it for the on-screen feedback

    cap.release()                                 # free the camera
    detector.close()                              # free the MediaPipe detector
    cv2.destroyAllWindows()                       # close the window
    print("Samples per label:")                   # final summary in the console
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" + REST_LABEL:  # every letter of the alphabet, then REST
        print(f"  {show_name(c)}: {counts.get(c, 0)}")  # shows 0 for labels not recorded yet


if __name__ == "__main__":  # run main() only when the file is executed directly
    main()
