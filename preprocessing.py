"""Prepare the raw signals: align sampling rates, fill gaps, band-pass."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

FS = 100
BAND = (0.7, 3.5)        # Hz, i.e. 42 to 210 bpm

def align_accelerometer(acc, length):
    return resample_poly(acc, 2, 1, axis=0)[:length]      # 50 Hz -> 100 Hz

def fill_gaps(x, bad):
    """Draw straight lines over bad samples so the filter does not ring."""
    idx = np.arange(len(x))
    return np.interp(idx, idx[~bad], x[~bad])

def bandpass(x):
    sos = butter(3, BAND, btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=0)
