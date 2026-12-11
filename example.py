"""Run both stages on a fixed snapshot with three UEs and six satellites."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from algorithm1 import extract_doppler
from algorithm2 import estimate_positions, fuse_counts
from signal_model import (EARTH_RADIUS, latlon_to_ecef, theoretical_doppler,
                          zadoff_chu, pilot_signal, add_noise)


def main():
    # Fixed satellite geometry and ground positions.
    users = latlon_to_ecef([[-0.12, -0.15], [0.14, 0.16], [0.16, -0.08]])
    satellite_latlon = np.array([[-3, -2], [2, -3], [3, 1], [-2, 3], [0, -4], [4, 0]])
    satellites = latlon_to_ecef(satellite_latlon, EARTH_RADIUS + 550e3)
    headings = [0, 70, 140, 210, 280, 330]
    satellite_count = len(satellites)
    velocities = np.zeros((satellite_count, 3))

    for satellite in range(satellite_count):
        latitude = np.deg2rad(satellite_latlon[satellite, 0])
        longitude = np.deg2rad(satellite_latlon[satellite, 1])
        heading = np.deg2rad(headings[satellite])
        east = np.array([-np.sin(longitude), np.cos(longitude), 0])
        north = np.array([-np.sin(latitude) * np.cos(longitude),
                          -np.sin(latitude) * np.sin(longitude),
                          np.cos(latitude)])
        direction = np.cos(heading) * east + np.sin(heading) * north
        velocities[satellite] = 7580 * direction

    # Pilot and observation parameters.
    sample_interval = 1e-5
    snr_db = 15.0
    candidate_limit = 12
    epsilon = 0.005
    pilot = zadoff_chu(2047)
    gains = np.array([1, np.exp(0.8j), np.exp(-0.6j)])
    true_frequencies = theoretical_doppler(satellites, velocities, users)
    rng = np.random.default_rng(2033)

    # Extract unlabeled Doppler measurements independently at each satellite.
    measurements = []
    local_counts = []
    for satellite in range(satellite_count):
        frequencies = true_frequencies[satellite]
        clean = pilot_signal(frequencies, gains, pilot, sample_interval)
        received = add_noise(clean, gains, snr_db, rng)
        count, extracted = extract_doppler(
            received, pilot, candidate_limit, epsilon, sample_interval)
        print(f'S{satellite + 1}: K_hat={count}, Doppler (Hz)={extracted}', flush=True)
        if count is None:
            print('No source-count plateau found. Positioning skipped.')
            return
        local_counts.append(count)
        measurements.append(extracted)

    # Fuse local counts and estimate the UE positions.
    fused_count = fuse_counts(local_counts)
    search_region = ((-0.5, 0.5), (-0.5, 0.5))
    print(f'Fused UE count: {fused_count}. Starting three DE runs.', flush=True)
    estimated = estimate_positions(
        measurements, satellites, velocities, fused_count, search_region)
    print('Estimate   Latitude (deg)   Longitude (deg)')
    for index, (x, y, z) in enumerate(estimated, start=1):
        latitude = np.rad2deg(np.arctan2(z, np.hypot(x, y)))
        longitude = np.rad2deg(np.arctan2(y, x))
        print(f'{index:8d}   {latitude:14.7f}   {longitude:15.7f}')

    # Match estimates to ground truth for evaluation only.
    distances = np.zeros((len(users), len(estimated)))
    for user in range(len(users)):
        for candidate in range(len(estimated)):
            difference = users[user] - estimated[candidate]
            distances[user, candidate] = np.linalg.norm(difference)

    rows, cols = linear_sum_assignment(distances)
    matched_errors = distances[rows, cols]
    mean_error = np.mean(matched_errors)
    print(f'Matched UEs: {len(rows)}/{len(users)}')
    print('Matched position errors (m):', matched_errors)
    print(f'Matched MPE: {mean_error:.6f} m')


if __name__ == '__main__':
    main()
