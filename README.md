# Multi-UE positioning with unlabeled LEO Doppler measurements

This Python implementation estimates ground user equipment (UE) positions from a common uplink pilot observed by multiple low Earth orbit (LEO) satellites. Algorithm 1 estimates the number of UEs and their Doppler shifts independently at each satellite. Algorithm 2 estimates ground positions by matching the unlabeled measurements to predicted Doppler shifts.

## Run the example

From this directory, install the dependencies and run the fixed three-UE, six-satellite example:

```sh
python -m pip install -r requirements.txt
python example.py
```

The example prints per-satellite counts and frequencies, the fused count, estimated latitude and longitude in degrees, and matched position errors in meters. It uses ground truth for signal generation and final evaluation. The reported mean positioning error (MPE) averages Euclidean distances over matched pairs. The matched count is printed alongside it.

Run the deterministic tests with `python -m unittest -v`.

## Signal model

[signal_model.py](signal_model.py) constructs the effective synchronized baseband observation for each satellite:

```text
y[n] = p[n] sum_k A_k exp(j 2 pi f_k n T) + w[n],    n = 1, ..., N.
```

Here `p` is a shared unit-modulus pilot, `A_k` is a constant complex gain, and `f_k` is a Doppler shift in Hz. The example uses a length-2047 Zadoff-Chu pilot, a sampling interval of 10 microseconds and a 15 dB average per-UE SNR. The complex white Gaussian noise has variance `mean(abs(gains)**2) / 10**(snr_db/10)` per sample, split equally between its real and imaginary parts. The observations are modeled at the input to Doppler extraction, assuming residual timing and frequency-reference offsets are negligible.

## Algorithm interfaces

1. Call `extract_doppler(received, pilot, candidate_limit, epsilon, sample_interval)` for each satellite. Algorithm 1 uses a Hankel SVD and selects the first candidate count for which two consecutive relative flatness increments fall below `epsilon`. It returns the local count and a one-dimensional array of ESPRIT frequencies in Hz. The example uses `candidate_limit=12` and `epsilon=0.005`. The largest confirmable count is `candidate_limit - 2`. If no plateau is found, the function returns `None` and an empty array. See [algorithm1.py](algorithm1.py).
2. Call `fuse_counts(local_counts)` on the decided counts to obtain the most frequent value, choosing the larger count in a tie. The example stops if any local count is undecided.
3. Call `estimate_positions(measurements, satellite_positions, satellite_velocities, user_count, search_region)` with the fused count. Supply one frequency array per satellite, satellite ECEF positions in meters, velocities in m/s, and bounds in degrees as `((lat_min, lat_max), (lon_min, lon_max))`. Algorithm 2 pads each satellite's assignment matrix to accommodate unequal counts. Only actual measurement matches contribute to the loss. Three independent DE/best/1/bin runs search the region, and the run with the lowest loss supplies the returned ECEF positions (shape `(user_count, 3)`, in meters). See [algorithm2.py](algorithm2.py).

By default, each DE run uses a population of `30 * (2 * user_count)`, a mutation factor of 0.7 and a crossover probability of 0.9. Initialization plus at most 299 generations per run gives a total budget of at most 900 population evaluations across the three runs.
