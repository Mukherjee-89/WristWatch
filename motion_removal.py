"""Subtract whatever the light and motion sensors can explain."""
import numpy as np
from preprocessing import bandpass

def remove_reference(signal, refs):
    """Least squares: find the mix of reference signals that best matches
    `signal`, then subtract it."""
    weights, *_ = np.linalg.lstsq(refs, signal, rcond=None)
    return signal - refs @ weights

def clean_window(ppg, acc, ambient):
    y = bandpass(ppg)
    y = remove_reference(y, bandpass(ambient)[:, None])
    a = bandpass(acc)
    delayed = np.hstack([np.roll(a, k, axis=0) for k in (0, 4, 8, 12)])
    return remove_reference(y, delayed)


FS_HZ = 100          # accelerometer is already aligned to 100 Hz
MOVING_G = 0.1       # below this shake level the person is treated as not stepping

def step_rate_from_acc(acc, window_s=8):
    """Steps per minute for every sample, worked out only from the accelerometer.
    NaN means no stepping was detected."""
    out = np.full(len(acc), np.nan)
    for sec in range(window_s, len(acc) // FS_HZ + 1):
        x = acc[(sec - window_s) * FS_HZ:sec * FS_HZ]
        x = x - x.mean(axis=0)
        if np.sqrt((x ** 2).sum(axis=1).mean()) < MOVING_G:
            continue
        power = (np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], 8192, axis=0)) ** 2).sum(axis=1)
        f = np.fft.rfftfreq(8192, 1 / FS_HZ)
        keep = (f >= 0.5) & (f <= 15)
        out[(sec - 1) * FS_HZ:sec * FS_HZ] = f[keep][np.argmax(power[keep])] * 60
    return out
