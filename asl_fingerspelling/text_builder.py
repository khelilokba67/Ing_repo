# text_builder.py - turns the stream of per-frame letter predictions into readable text.
# Rules: a letter is typed when it DOMINATES the last HOLD_SECONDS (not when it is perfect on every frame, so a
# few wrong or missing frames no longer cancel the letter); a sign must be released before the same letter can be
# typed again (needed for words like "HELLO"); a longer absence of the hand adds a space between words.
# All delays are measured in SECONDS, so the behavior is the same at 15, 30 or 60 frames per second.

import time  # standard library: the clock used to measure delays in seconds
from collections import deque, Counter  # deque = list with fast removal at the front; Counter = counts votes

HOLD_SECONDS = 0.6       # how long a letter must stay dominant before it is typed (also the voting window length)
AGREEMENT = 0.8          # share of the frames in the window that must show the SAME letter (0.8 = 80%)
MIN_FRAMES = 5           # minimum number of frames in the window (protects against a very low frame rate)
RELEASE_SECONDS = 0.35   # hand absent this long, or sign changed this long: the typed letter is "released"
RELEASE_SHARE = 0.3      # sign counts as changed when the typed letter fills less than 30% of the recent frames
SPACE_SECONDS = 1.5      # hand absent this long: a space is inserted (word break)


class TextBuilder:
    def __init__(self):
        # Called ONCE at startup by hand_gesture_ml.py.
        self.text = ""             # the sentence typed so far (read by the display and saved by the 's' key)
        self.history = deque()     # recent frames as (time, letter or None) pairs; only the last HOLD_SECONDS are kept
        self.window_start = None   # time the current voting window started filling (None = hand not seen yet)
        self.last_typed = None     # last letter typed: blocks typing it again until the sign is released
        self.last_seen = None      # time of the last frame that contained a hand
        self.space_pending = False  # True while a space may still be added for the current absence of the hand
        self._progress = 0.0       # 0.0 to 1.0, value of the "hold" bar (read through the progress property)

    def update(self, letter, hand_present, now=None):
        # Called ONCE PER FRAME by hand_gesture_ml.py.
        # letter = predicted letter, or None if unsure; hand_present = True when a hand is visible;
        # now = current time in seconds (the real clock by default; tests can pass a fake one).
        if now is None:                              # normal use: ask the clock
            now = time.monotonic()                   # monotonic = never jumps backwards when the system clock changes
        if not hand_present:                         # hand not visible on this frame
            self._handle_absence(now)                # may release the letter or add a space
            return                                   # nothing else to do for this frame
        self.last_seen = now                         # remember when a hand was last visible
        self.space_pending = True                    # a future absence may add a space again
        if self.window_start is None:                # first frame of a new voting window
            self.window_start = now                  # the window starts filling now
        self.history.append((now, letter))           # store this frame's vote (letter may be None = unsure)
        while self.history and now - self.history[0][0] > HOLD_SECONDS:  # remove votes older than the window
            self.history.popleft()                   # oldest vote leaves the window
        self._check_release(now)                     # has the typed sign been released?
        self._try_type(now)                          # does one letter dominate the window now?

    def _handle_absence(self, now):
        # Called by update() on every frame WITHOUT a hand.
        # Short tracking dropouts (a frame or two) are ignored on purpose: nothing resets until RELEASE_SECONDS.
        self._progress = 0.0                         # the hold bar is empty while no hand is visible
        if self.last_seen is None:                   # no hand has been seen yet: nothing to release or separate
            return
        gap = now - self.last_seen                   # how long the hand has been missing
        if gap >= RELEASE_SECONDS:                   # long enough to be a real release, not a tracking glitch
            self.last_typed = None                   # the same letter may be typed again (double letters)
            self.history.clear()                     # old votes no longer describe the current sign
            self.window_start = None                 # the next appearance of the hand starts a fresh window
        if gap >= SPACE_SECONDS and self.space_pending:  # hand away long enough for a word break, once per absence
            self.add_space()                         # insert the space
            self.space_pending = False               # do not insert a second one during the same absence

    def _check_release(self, now):
        # Called by update() on every frame WITH a hand.
        # Unlocks the typed letter when the sign has clearly changed or relaxed while the hand stays visible.
        if self.last_typed is None:                  # nothing is locked: nothing to release
            return
        recent = [lbl for (t, lbl) in self.history if now - t <= RELEASE_SECONDS]  # votes of the last moments
        if len(recent) >= 3 and recent.count(self.last_typed) / len(recent) < RELEASE_SHARE:
            self.last_typed = None                   # the typed letter is gone from the recent frames: unlock it

    def _try_type(self, now):
        # Called by update() on every frame WITH a hand.
        # Types the dominant letter when the window is full, the agreement is high enough and it is not locked.
        self._progress = 0.0                         # default: nothing pending
        votes = Counter(lbl for _, lbl in self.history if lbl is not None)  # count each letter (None is skipped)
        if not votes:                                # no confident letter in the window
            return
        winner, count = votes.most_common(1)[0]      # the letter with the most votes and its vote count
        if winner == self.last_typed:                # this letter was already typed and is still held
            return                                   # nothing is pending, so the bar stays empty
        share = count / len(self.history)            # fraction of ALL frames (unsure ones included) for the winner
        filled = min((now - self.window_start) / HOLD_SECONDS, 1.0)  # how much of the hold time has passed
        self._progress = filled * min(share / AGREEMENT, 1.0)        # hold bar: time AND agreement must both grow
        if filled >= 1.0 and share >= AGREEMENT and len(self.history) >= MIN_FRAMES:
            self.text += winner                      # type the letter
            self.last_typed = winner                 # lock it so the held sign is not typed again
            self._progress = 0.0                     # the bar empties after typing

    @property
    def progress(self):
        # Called ONCE PER FRAME by the display code to draw the "hold" bar (0.0 to 1.0).
        return self._progress                        # computed inside update(); only read here

    def add_space(self):
        # Called automatically after a long absence of the hand (_handle_absence) and when SPACE is pressed.
        if self.text and not self.text.endswith(" "):  # no space at the start or two spaces in a row
            self.text += " "

    def backspace(self):
        # Called when the BACKSPACE key is pressed: removes the last character.
        self.text = self.text[:-1]

    def clear(self):
        # Called when the 'c' key is pressed: empties the text and restarts the voting from zero.
        self.text = ""                               # empty sentence
        self.last_typed = None                       # allows the first letter of the new text to be typed at once
        self.history.clear()                         # forget the old votes
        self.window_start = None                     # the next frame starts a fresh window
        self._progress = 0.0                         # the hold bar is empty
