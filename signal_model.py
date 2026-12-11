"""Synchronized baseband pilot model and spherical-Earth Doppler geometry."""

import numpy as np

EARTH_RADIUS = 6378137.0
WAVELENGTH = 3.0e8 / 2.0e9


def latlon_to_ecef(latlon_deg, radius=EARTH_RADIUS):
    """Convert (latitude, longitude) pairs in degrees to ECEF positions in meters."""
    point_count = len(latlon_deg)
    positions = np.zeros((point_count, 3))

    for index in range(point_count):
        latitude = np.deg2rad(latlon_deg[index][0])
        longitude = np.deg2rad(latlon_deg[index][1])
        positions[index, 0] = radius * np.cos(latitude) * np.cos(longitude)
        positions[index, 1] = radius * np.cos(latitude) * np.sin(longitude)
        positions[index, 2] = radius * np.sin(latitude)

    return positions


def theoretical_doppler(satellite_positions, satellite_velocities,
                        user_positions, wavelength=WAVELENGTH):
    """Compute the (S, K) Doppler shifts in Hz using UE-to-satellite directions."""
    satellite_positions = np.asarray(satellite_positions)
    satellite_velocities = np.asarray(satellite_velocities)
    user_positions = np.asarray(user_positions)
    satellite_count = len(satellite_positions)
    user_count = len(user_positions)
    frequencies = np.zeros((satellite_count, user_count))

    for satellite in range(satellite_count):
        for user in range(user_count):
            displacement = satellite_positions[satellite] - user_positions[user]
            distance = np.linalg.norm(displacement)
            radial_velocity = np.dot(satellite_velocities[satellite], displacement) / distance
            frequencies[satellite, user] = radial_velocity / wavelength

    return frequencies


def zadoff_chu(length, root=1):
    """Generate a unit-modulus Zadoff-Chu pilot of odd length coprime to root."""
    n = np.arange(length)
    phase = -np.pi * root * n * (n + 1) / length
    pilot = np.exp(1j * phase)
    return pilot


def pilot_signal(dopplers_hz, gains, pilot, sample_interval):
    """Superpose the UE signals at one satellite for sample indices 1 through N."""
    sample_count = len(pilot)
    user_count = len(dopplers_hz)
    time = np.arange(1, sample_count + 1) * sample_interval
    signal = np.zeros(sample_count, dtype=complex)

    for user in range(user_count):
        phase = 2 * np.pi * dopplers_hz[user] * time
        user_signal = gains[user] * pilot * np.exp(1j * phase)
        signal = signal + user_signal

    return signal


def add_noise(clean_signal, gains, snr_db, rng):
    """Add complex white Gaussian noise at the specified average per-UE SNR (dB)."""
    user_powers = np.abs(gains) ** 2
    average_user_power = np.mean(user_powers)
    snr_linear = 10.0 ** (snr_db / 10)
    noise_power = average_user_power / snr_linear

    sample_count = len(clean_signal)
    real_noise = rng.standard_normal(sample_count)
    imaginary_noise = rng.standard_normal(sample_count)
    noise = np.sqrt(noise_power / 2) * (real_noise + 1j * imaginary_noise)
    received_signal = clean_signal + noise
    return received_signal
