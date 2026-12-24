"""Core heart-rate pipeline for real PPG and accelerometer recordings."""
import numpy as np
from preprocessing import FS, align_accelerometer, fill_gaps
from motion_removal import clean_window
from heart_rate import estimate_hr
from quality_check import bad_samples, is_no_data, quality_flag

WINDOW_S = 8

def run_pipeline(ppg, acc, ambient, step_rate=None, window_s=None):
    """Return one estimated heart rate and quality flag per second."""
    ppg = np.asarray(ppg, dtype=float)
    acc = align_accelerometer(np.asarray(acc, dtype=float), len(ppg))
    ambient = np.asarray(ambient, dtype=float)
    window_s = WINDOW_S if window_s is None else int(window_s)
    if len(ambient) != len(ppg):
        raise ValueError("ambient and PPG must have the same number of samples")
    if window_s < 2:
        raise ValueError("window_s must be at least 2 seconds")
    if step_rate is not None and len(step_rate) < len(ppg):
        raise ValueError("step_rate must have at least one value per PPG sample")

    bad = bad_samples(ppg)
    n = len(ppg) // FS
    hr = np.full(n, np.nan)
    flags = np.full(n, "no data", dtype=object)
    previous, untrusted = None, 0

    for sec in range(window_s, n):
        s = slice((sec - window_s) * FS, sec * FS)
        if not is_no_data(bad[s]):
            cleaned = clean_window(fill_gaps(ppg[s], bad[s]), acc[s], ambient[s])
            hr[sec], confidence = estimate_hr(cleaned, previous)

            cadence = None
            if step_rate is not None:
                cadence_values = np.asarray(step_rate[(sec - 1) * FS:sec * FS], dtype=float)
                finite = cadence_values[np.isfinite(cadence_values)]
                if finite.size:
                    cadence = float(np.mean(finite))

            flags[sec] = quality_flag(bad[s], confidence, hr[sec], previous, cadence)

        if flags[sec] == "good":
            previous, untrusted = hr[sec], 0
        else:
            untrusted += 1
            if untrusted > 10:
                previous = None
    return hr, flags


if __name__ == "__main__":
    # Keep run_pipeline() unchanged; this entry point runs the real-sensor
    # with/without-cadence comparison requested in Question 1(a)-(b).
    from real_data import main as run_real_sensor_comparison
    run_real_sensor_comparison()
