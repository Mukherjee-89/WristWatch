"""Compare real-data quality flags with and without accelerometer-derived cadence.

Run from this folder:
    python real_data.py

Place the paired DATA_*.mat and DATA_*_BPMtrace.mat files in Training_data/.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

from heart_rate import estimate_hr
from quality_check import bad_samples, is_no_data, quality_flag
from motion_removal import clean_window
from preprocessing import fill_gaps
from preprocessing import FS, align_accelerometer
from motion_removal import step_rate_from_acc

FOLDER = Path(__file__).parent / "Training_data"


def load_recording(path):
    """Load PPG and 3-axis accelerometer; convert 125 Hz to pipeline rates."""
    sig = loadmat(path)["sig"]
    ppg = sig[-5].astype(float)
    acc = sig[-3:].T.astype(float)
    ppg = (ppg - np.median(ppg)) / (np.std(ppg) + 1e-12)
    ppg = resample_poly(ppg, 4, 5)          # PPG: 125 -> 100 Hz
    acc = resample_poly(acc, 2, 5, axis=0)  # accelerometer: 125 -> 50 Hz
    return ppg, acc


def load_reference(path):
    """Return reference BPM trace if present; otherwise None."""
    ref_path = path.with_name(path.stem + "_BPMtrace.mat")
    if not ref_path.exists():
        return None
    return np.asarray(loadmat(ref_path)["BPM0"]).ravel()




def compare_flags_once(ppg, acc, ambient, cadence, window_s=8):
    """Compute both flag streams while cleaning each PPG window only once."""
    ppg = np.asarray(ppg, dtype=float)
    acc = align_accelerometer(np.asarray(acc, dtype=float), len(ppg))
    bad = bad_samples(ppg)
    n = len(ppg) // FS
    hr = np.full(n, np.nan)
    before = np.full(n, "no data", dtype=object)
    after = np.full(n, "no data", dtype=object)
    prev_before = prev_after = None
    untrusted_before = untrusted_after = 0

    for sec in range(window_s, n):
        window = slice((sec - window_s) * FS, sec * FS)
        if not is_no_data(bad[window]):
            cleaned = clean_window(fill_gaps(ppg[window], bad[window]),
                                   acc[window], ambient[window])
            bpm_b, conf_b = estimate_hr(cleaned, prev_before)
            bpm_a, conf_a = estimate_hr(cleaned, prev_after)
            hr[sec] = bpm_a
            before[sec] = quality_flag(bad[window], conf_b, bpm_b, prev_before, None)

            cadence_values = np.asarray(cadence[(sec - 1) * FS:sec * FS], dtype=float)
            finite = cadence_values[np.isfinite(cadence_values)]
            current_cadence = float(np.mean(finite)) if finite.size else None
            after[sec] = quality_flag(bad[window], conf_a, bpm_a, prev_after, current_cadence)

        if before[sec] == "good":
            prev_before, untrusted_before = bpm_b, 0
        else:
            untrusted_before += 1
            if untrusted_before > 10:
                prev_before = None

        if after[sec] == "good":
            prev_after, untrusted_after = bpm_a, 0
        else:
            untrusted_after += 1
            if untrusted_after > 10:
                prev_after = None
    return hr, before, after


def main():
    files = sorted(p for p in FOLDER.glob("DATA_*.mat") if "BPMtrace" not in p.name)
    if not files:
        raise SystemExit(f"No DATA recordings found in {FOLDER}")

    rows = []
    total_changed = total_good_to_degraded = total_degraded_to_good = 0
    total_overlap = total_before_good_overlap = total_valid_cadence = 0
    print("REAL SENSOR DATA: QUALITY FLAGS BEFORE AND AFTER STEP-RATE RULE")
    print("Before: no step rate supplied. After: accelerometer-derived step rate.\n")
    print(f"{'Recording':18} {'Good B/A':>11} {'Degraded B/A':>15} {'No-data B/A':>13} {'Changed':>8} {'G->D':>6} {'D->G':>6}")

    for path in files:
        ppg, acc = load_recording(path)
        ambient = np.zeros(len(ppg), dtype=float)  # no ambient-light channel in this dataset
        aligned_acc = align_accelerometer(acc, len(ppg))
        cadence = step_rate_from_acc(aligned_acc)

        hr_after, flags_before, flags_after = compare_flags_once(
            ppg, acc, ambient, cadence
        )
        hr_before = hr_after

        changed_idx = np.flatnonzero(flags_before != flags_after)
        gd_idx = np.flatnonzero((flags_before == "good") & (flags_after == "degraded"))
        dg_idx = np.flatnonzero((flags_before == "degraded") & (flags_after == "good"))

        # Numerical evidence for part (b): count seconds where cadence exists,
        # and where HR is within the configured 5 BPM overlap threshold.
        valid_cadence_seconds = 0
        overlap_seconds = 0
        good_and_overlap = 0
        for sec in range(8, len(flags_before)):
            cv = cadence[max(0, (sec - 1) * FS):sec * FS]
            cv = cv[np.isfinite(cv)]
            if not cv.size or not np.isfinite(hr_after[sec]):
                continue
            valid_cadence_seconds += 1
            step = float(np.mean(cv))
            diff = abs(float(hr_after[sec]) - step)
            if diff <= 5.0:
                overlap_seconds += 1
                if flags_before[sec] == "good":
                    good_and_overlap += 1

        total_changed += len(changed_idx)
        total_good_to_degraded += len(gd_idx)
        total_degraded_to_good += len(dg_idx)
        total_valid_cadence += valid_cadence_seconds
        total_overlap += overlap_seconds
        total_before_good_overlap += good_and_overlap

        ref = load_reference(path)
        mae_text = "n/a"
        if ref is not None:
            # Each BPM reference corresponds to an 8-second window, updated every 2 seconds.
            ref_sec = 8 + 2 * np.arange(len(ref))
            keep = ref_sec < len(hr_before)
            ref_sec, ref = ref_sec[keep], ref[keep]
            valid = np.isfinite(hr_before[ref_sec]) & np.isfinite(ref)
            if np.any(valid):
                mae_text = f"{np.mean(np.abs(hr_before[ref_sec][valid] - ref[valid])):.1f}"

        counts_b = {name: int(np.sum(flags_before == name)) for name in ("good", "degraded", "no data")}
        counts_a = {name: int(np.sum(flags_after == name)) for name in ("good", "degraded", "no data")}
        print(f"{path.stem:18} {counts_b['good']:5d}/{counts_a['good']:<5d} "
              f"{counts_b['degraded']:6d}/{counts_a['degraded']:<6d} "
              f"{counts_b['no data']:5d}/{counts_a['no data']:<5d} "
              f"{len(changed_idx):8d} {len(gd_idx):6d} {len(dg_idx):6d}")

        for sec in gd_idx:
            cv = cadence[max(0, (sec - 1) * FS):sec * FS]
            cv = cv[np.isfinite(cv)]
            step = float(np.mean(cv)) if cv.size else float("nan")
            difference = abs(float(hr_after[sec]) - step) if np.isfinite(step) else float("nan")
            print(f"  second {sec}: good -> degraded; HR={hr_after[sec]:.1f} BPM, "
                  f"step rate={step:.1f} BPM, difference={difference:.1f} BPM")

        rows.append({
            "recording": path.stem,
            "good_before": int(np.sum(flags_before == "good")),
            "good_after": int(np.sum(flags_after == "good")),
            "changed_seconds": int(len(changed_idx)),
            "good_to_degraded_seconds": int(len(gd_idx)),
            "degraded_to_good_seconds": int(len(dg_idx)),
            "degraded_before": counts_b["degraded"],
            "degraded_after": counts_a["degraded"],
            "no_data_before": counts_b["no data"],
            "no_data_after": counts_a["no data"],
            "valid_cadence_seconds": valid_cadence_seconds,
            "cadence_overlap_le_5_bpm_seconds": overlap_seconds,
            "before_good_and_overlap_seconds": good_and_overlap,
            "changed_second_indices": ";".join(map(str, changed_idx.tolist())),
            "good_to_degraded_indices": ";".join(map(str, gd_idx.tolist())),
            "reference_mae_bpm": mae_text,
        })

    out = Path(__file__).parent / "real_data_q1_results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSUMMARY — ANSWERS TO QUESTION 1(a) AND 1(b)")
    print(f"Recordings processed: {len(files)}")
    print(f"Total changed seconds: {total_changed}")
    print(f"Good -> degraded: {total_good_to_degraded}")
    print(f"Degraded -> good: {total_degraded_to_good}")
    print(f"Valid accelerometer-cadence seconds: {total_valid_cadence}")
    print(f"Seconds with |HR - step rate| <= 5 BPM: {total_overlap}")
    print(f"Of those, seconds that were GOOD before applying cadence: {total_before_good_overlap}")
    if total_changed == 0:
        print("WHY ZERO CHANGES: no quality flag changed in this dataset. Use the counts above: "
              "cadence can only change a GOOD result when cadence is available, the HR/cadence "
              "difference is <= 5 BPM, and the other quality checks already pass.")
    else:
        print("WHY FLAGS CHANGED: the cadence rule is abs(HR - step rate) <= 5 BPM. "
              "The overlap and GOOD-before counts above quantify how often that condition "
              "could affect a previously-GOOD result; the per-second lines above show the evidence.")
    print(f"Detailed results saved to: {out.name}")


if __name__ == "__main__":
    main()
