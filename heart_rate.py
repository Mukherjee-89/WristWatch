import numpy as np                  # Imports NumPy for mathematical and signal calculations.
from preprocessing import FS, BAND  # Imports sampling frequency and valid heart-rate frequency range.


def estimate_hr(x, previous=None):   # Defines a function to estimate heart rate; previous is optional.
    """Return (bpm, confidence)."""  # Returns estimated BPM and confidence score.

    nfft = 8192                      # Sets the number of points used for the FFT calculation.

    power = np.abs(np.fft.rfft(       # Calculates the power of each frequency component.
        x * np.hanning(len(x)),      # Applies a Hanning window to reduce signal-edge effects.
        nfft                         # Uses 8192 points for the FFT calculation.
    )) ** 2                          # Squares the magnitude to calculate frequency power.

    f = np.fft.rfftfreq(              # Calculates the frequency value for each FFT component.
        nfft,                         # Uses the same FFT size as above.
        1 / FS                        # Converts sampling frequency into the time between samples.
    )

    in_band = (f >= BAND[0]) & (f <= BAND[1])  # Checks which frequencies fall within the valid heart-rate range.

    score = np.where(in_band, power, 0)       # Keeps valid frequency power and ignores frequencies outside the range.

    if previous is not None:                  # Checks whether a previous heart-rate reading is available.

        score = score * np.exp(                # Gives more preference to frequencies near the previous BPM.
            -0.5 * ((f * 60 - previous) / 25) ** 2  # Converts Hz to BPM and reduces the score for distant BPM values.
        )

    peak = f[np.argmax(score)]                # Finds the frequency having the highest final score.

    confidence = power[                        # Selects frequency power around the strongest frequency.
        np.abs(f - peak) <= 0.15               # Considers frequencies within 0.15 Hz of the selected peak.
    ].sum() / (                                # Adds the selected frequency power together.
        power[in_band].sum() + 1e-12           # Divides by total valid frequency power; avoids division by zero.
    )

    return peak * 60, confidence               # Converts the selected frequency into BPM and returns confidence.