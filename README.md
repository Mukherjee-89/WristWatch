# Real sensor Q1 experiment

This folder contains the real-sensor-data version of the Q1 step-rate experiment.
It uses the ten uploaded recordings and their paired BPM reference files.

## Run it

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Install the required packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Run:

   ```bash
   python real_data.py
   ```

The script reads every `DATA_*.mat` recording in `Training_data/` and writes
`real_data_q1_results.csv` in this folder.

## What `real_data.py` does

1. Loads the PPG and three accelerometer axes from each MATLAB recording.
2. Converts the PPG from 125 Hz to 100 Hz and the accelerometer from 125 Hz
   to 50 Hz, which are the input rates expected by the pipeline.
3. Normalizes the PPG because the real sensor units differ from the simulated
   signal units. The dataset does not contain an ambient-light channel, so a
   zero-valued placeholder is passed for ambient light.
4. Estimates cadence from the accelerometer using `step_rate_from_acc`.
5. Runs the quality assessment twice on the same recording:
   - **Before:** no step rate is supplied.
   - **After:** the measured accelerometer step rate is supplied.
6. Compares the flags and reports seconds that changed from `good` to
   `degraded`. The rule in `quality_check.py` causes this when the estimated
   heart rate and cadence are within 5 BPM.
7. If a matching BPM trace exists, calculates heart-rate MAE against it.
   BPM reference traces are used only for accuracy measurement, not for
   calculating cadence.

## How the accelerometer step rate is estimated

`motion_removal.py` examines a rolling 8-second accelerometer window for each
second. It removes each axis' mean, checks whether movement is above the
configured 0.1 g threshold, then finds the strongest frequency between
0.5 Hz and 15 Hz using an FFT. That frequency is multiplied by 60 to express
it as a rate per minute. If movement is not detected, the result is NaN and
the quality rule is not applied for that second.

## Files needed

- `real_data.py`: real-data loader, comparison, and CSV output.
- `main.py`: shared heart-rate processing pipeline.
- `preprocessing.py`: sampling-rate alignment, gap filling, and band-pass filter.
- `motion_removal.py`: motion removal and accelerometer cadence estimation.
- `heart_rate.py`: FFT-based heart-rate estimator.
- `quality_check.py`: signal checks and the step-rate overlap rule.
- `Training_data/`: ten PPG/accelerometer recordings and ten BPM reference files.

The simulator and simulation-only evaluation files are intentionally excluded
from this real-data package.

## Results from the uploaded recordings

The tested recordings produced 15 `good` -> `degraded` flag changes across
10 recordings. The other recordings/seconds remained unchanged because the
cadence-overlap condition was not met. The exact per-recording summary is in
`real_data_q1_results.csv`.