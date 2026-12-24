
import numpy as np                         # Imports NumPy for mathematical calculations and working with arrays.
from preprocessing import FS               # Imports sampling frequency (samples collected per second) from preprocessing.py.


SATURATION = 20.0                           # Maximum sensor threshold; readings reaching 20 or above are considered saturated.
MIN_CONFIDENCE = 0.45                       # Minimum confidence score required for a good heart-rate estimate.


OK, FLAT, SATURATED, MISSING = 0, 1, 2, 3  # Assigns numbers to four signal conditions: normal, flat, saturated and missing.
REASONS = {FLAT: "flat-line (possible contact loss)",  # Explains why a signal is classified as flat.
           SATURATED: "saturated (sensor at its limit)", # Explains that the sensor has reached its measurement limit.
           MISSING: "missing readings (invalid data)"}  # Explains that some sensor readings are unavailable or invalid.


def bad_reasons(ppg):                       # Defines a function that checks the PPG signal and identifies bad readings.
    reason = np.full(len(ppg), OK, dtype=int) # Initially marks every reading as OK (0); creates an integer array.
    n = FS // 2                              # Calculates the number of samples in half a second.
    for i in range(0, len(ppg), n):          # Goes through the PPG signal block by block.
        if np.ptp(ppg[i:i + n]) < 0.02:     # Checks whether the difference between maximum and minimum is below 0.02.
            reason[i:i + n] = FLAT           # Marks all readings in this block as FLAT (1) if there is very little variation.
    reason[np.abs(np.nan_to_num(ppg)) >= SATURATION] = SATURATED  # Finds readings whose absolute value reaches 20 and marks them SATURATED (2).
    reason[np.isnan(ppg)] = MISSING         # Finds missing (NaN) readings and marks them as MISSING (3).
    return reason                            # Returns the final classification of every PPG reading.


def bad_samples(ppg):                        # Defines a function that identifies whether each PPG reading is good or bad.
    return bad_reasons(ppg) != OK            # Returns True for bad readings and False for readings classified as OK.


def bad_segments(ppg):                       # Defines a function that finds continuous sections of bad readings.
    """List of (reason, start_s, end_s) for each run of the same bad reason."""  # Explains the information returned by this function.
    reason, segments, start = bad_reasons(ppg), [], 0  # Gets the classifications, creates an empty segment list and starts at index 0.
    for i in range(1, len(reason) + 1):       # Checks each classification to find where a continuous segment ends.
        if i == len(reason) or reason[i] != reason[start]:  # Checks whether the signal has reached its end or its classification has changed.
            if reason[start] != OK:           # Checks whether the completed segment is bad rather than normal.
                segments.append((int(reason[start]), start / FS, i / FS))  # Stores the reason, starting time and ending time in seconds.
            start = i                         # Updates the starting index to begin checking the next segment.
    return segments                           # Returns the list of all identified bad segments.


def is_no_data(bad):                          # Defines a function that checks whether too much of the signal is unusable.
    return bad.mean() > 0.4 or bad[-2 * FS:].all()  # Returns True if more than 40% of readings are bad OR the last 2 seconds are entirely bad.


def quality_flag(bad, confidence, bpm, previous, step_rate=None):  # Defines a function to decide whether the heart-rate estimate is good or degraded.
    jumped = previous is not None and abs(bpm - previous) > 10  # Checks whether the current BPM has changed by more than 10 from the previous BPM.
    cadence_overlap = step_rate is not None and abs(bpm - step_rate) <= 5  # Checks whether BPM is within 5 of the step rate, suggesting possible movement interference.
    if bad.mean() < 0.1 and confidence >= MIN_CONFIDENCE and not jumped and not cadence_overlap:  # Checks that bad readings are below 10%, confidence is sufficient, and neither warning exists.
        return "good"                          # Returns good if all four conditions are satisfied.
    return "degraded"                          # Returns degraded if even one of the four conditions fails.
