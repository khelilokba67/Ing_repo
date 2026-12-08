
import csv  # standard library: reads the samples file
import string  # standard library: provides the alphabet to detect missing letters
import sys  # standard library: stops the program with a message when the data is not usable
from collections import Counter  # standard library: counts the mistakes of each (true, predicted) pair
import joblib  # saves the trained model to a file (installed together with scikit-learn)
import numpy as np  # arrays: the format scikit-learn expects
from sklearn.ensemble import RandomForestClassifier  # the classifier: many decision trees that vote

# shared settings: file names, number of features, REST label and the feature version stored in the model
from features import DATA_FILE, MODEL_FILE, FEATURE_VERSION, FEATURE_COUNT, REST_LABEL

MIN_PER_LETTER = 30    # a label with fewer samples is too weak to learn and is reported as an error
TEST_SHARE = 0.2       # the last 20% of each label's samples (in recording order) are kept for the test
GAP_SAMPLES = 15       # samples left out between training and test part, so neighbours never leak into the test
MIRROR_AUGMENT = True  # also train on mirrored copies: the model then reads the left hand too


def show_name(label):
    # Called when a label is printed. Returns the word REST for the rest label, the letter itself otherwise.
    return "REST" if label == REST_LABEL else str(label)


def load_data():
    # Called ONCE by main().
    # Reads the csv and returns X (the 63 numbers of every sample) and y (the matching labels), in file order.
    X, y, skipped = [], [], 0                      # X = features, y = labels, skipped = damaged rows
    with open(DATA_FILE, newline="") as f:         # open the samples file
        for row in csv.reader(f):                  # one row per sample
            if not row:                            # skip blank lines
                continue
            if len(row) != 1 + FEATURE_COUNT:      # a damaged or old-format row: skip it instead of crashing
                skipped += 1
                continue
            y.append(row[0])                       # first column = the label
            X.append([float(v) for v in row[1:]])  # remaining 63 columns = the features, as numbers
    if skipped:                                    # tell the user that some rows were ignored
        print(f"Warning - {skipped} damaged row(s) skipped.")
    return np.array(X), np.array(y)                # convert to arrays for scikit-learn


def split_in_order(y):
    # Called ONCE by main().
    # Splits by RECORDING ORDER instead of randomly: while a key is held, consecutive samples are almost identical,
    # and a random split would put twins in both parts and show an accuracy that is far too good.
    train_idx, test_idx = [], []                   # positions of the training and test samples
    for label in np.unique(y):                     # handle each label separately so every label is tested
        idx = np.where(y == label)[0]              # positions of this label's samples, already in recording order
        n_test = max(1, int(len(idx) * TEST_SHARE))   # size of the test part (the end of the recording)
        gap = min(GAP_SAMPLES, len(idx) // 10)     # samples dropped between the two parts
        train_idx.extend(idx[:len(idx) - n_test - gap])  # the beginning of the recording trains the model
        test_idx.extend(idx[len(idx) - n_test:])   # the end of the recording tests it
    return np.array(train_idx), np.array(test_idx)


def with_mirror(X, y):
    # Called twice by main() (evaluation model and final model).
    # Adds a mirrored copy of every sample: x coordinates are negated, which turns a right-hand sign into the same
    # sign made with the left hand (columns 0, 3, 6, ... of the 63 are the x values).
    if not MIRROR_AUGMENT:                         # option switched off: return the data unchanged
        return X, y
    flipped = X.copy()                             # copy so the original data stays untouched
    flipped[:, 0::3] *= -1.0                       # negate every x column
    return np.vstack([X, flipped]), np.concatenate([y, y])  # originals followed by mirrored copies, same labels


def new_model():
    # Called twice by main(). Returns an untrained classifier with the project's settings.
    return RandomForestClassifier(
        n_estimators=200,         # 200 trees: accurate and fast enough
        class_weight="balanced",  # labels with fewer samples are not drowned by labels with many
        random_state=42)          # fixed seed: the same data always gives the same model


def main():
    # Entry point: loads data, checks it, measures accuracy, then trains the final model and saves it.
    try:
        X, y = load_data()                         # read the recorded samples
    except FileNotFoundError:                      # collect.py was never run
        sys.exit("No data found. Run collect.py first.")

    labels, counts = np.unique(y, return_counts=True)  # which labels exist and how many samples each has
    weak = [show_name(l) for l, c in zip(labels, counts) if c < MIN_PER_LETTER]  # labels with too few samples
    if weak:                                       # not enough data for some labels
        sys.exit(f"Record at least {MIN_PER_LETTER} samples (100+ recommended) for: {', '.join(weak)}")
    missing = [c for c in string.ascii_uppercase if c not in labels]  # letters never recorded
    if missing:                                    # only a warning: a partial alphabet still trains
        print("Warning - no samples for:", ", ".join(missing))
    if REST_LABEL not in labels:                   # the rest class is optional but strongly recommended
        print("Warning - no REST samples: press SPACE in collect.py with a relaxed hand to record some.")

    train_idx, test_idx = split_in_order(y)        # fair split: beginning of each recording trains, end tests
    X_train, y_train = with_mirror(X[train_idx], y[train_idx])  # mirrored copies only for the TRAINING part
    model = new_model()                            # classifier used only to measure quality
    model.fit(X_train, y_train)                    # learn from the training part
    predicted = model.predict(X[test_idx])         # predict the hidden part
    print(f"Accuracy on unseen samples: {np.mean(predicted == y[test_idx]) * 100:.1f}%")  # honest estimate
    mistakes = Counter((t, p) for t, p in zip(y[test_idx], predicted) if t != p)  # (true, predicted) -> count
    if mistakes:                                   # show which letters are confused, so you know what to re-record
        print("Most confused (true -> predicted: count):")
        for (t, p), c in mistakes.most_common(5):  # the five most frequent mistakes
            print(f"  {show_name(t)} -> {show_name(p)}: {c}")

    X_all, y_all = with_mirror(X, y)               # final model: ALL samples, plus mirrored copies
    final_model = new_model()                      # a fresh classifier
    final_model.fit(X_all, y_all)                  # learn from everything to use every bit of data
    # the model is saved together with the feature version, so the live program can refuse an outdated model
    joblib.dump({"model": final_model, "feature_version": FEATURE_VERSION}, MODEL_FILE)
    print(f"Model saved to {MODEL_FILE} ({len(y)} samples, {len(labels)} labels)")


if __name__ == "__main__":  # run main() only when the file is executed directly
    main()
