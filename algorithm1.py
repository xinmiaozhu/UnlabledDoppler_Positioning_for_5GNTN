"""Algorithm 1: adaptive source counting and ESPRIT Doppler estimation."""

import numpy as np


def extract_doppler(received, pilot, candidate_limit, epsilon, sample_interval):
    """Return the local UE count and unlabeled frequencies in Hz.

    received and pilot are length-N vectors. The pilot has unit modulus and
    sample_interval is in seconds. If no plateau is found, return None and
    an empty frequency array.
    """
    # Step 1: Remove the pilot and construct the Hankel matrix.
    received = np.asarray(received, dtype=complex)
    pilot = np.asarray(pilot, dtype=complex)
    samples = received * np.conj(pilot)

    sample_count = len(samples)
    subarray_length = (sample_count + 1) // 2  # M = ceil(N / 2)
    column_count = sample_count - subarray_length + 1
    hankel_matrix = np.zeros((subarray_length, column_count), dtype=complex)

    for column in range(column_count):
        hankel_matrix[:, column] = samples[column:column + subarray_length]

    left_vectors, singular_values, _ = np.linalg.svd(hankel_matrix, full_matrices=False)

    # Step 2: Estimate the number of UEs from the residual spectrum.
    # Flatness is scale invariant. Floor tiny singular values before inversion.
    spectrum = singular_values / singular_values[0]
    spectrum = np.maximum(spectrum, np.finfo(float).eps)

    # Index k - 1 stores the flatness after discarding k singular values.
    flatness = np.zeros(candidate_limit)
    for count in range(1, candidate_limit + 1):
        noise_values = spectrum[count:]
        noise_count = len(noise_values)
        harmonic_mean = noise_count / np.sum(1.0 / noise_values)
        root_mean_square = np.sqrt(np.sum(noise_values ** 2) / noise_count)
        flatness[count - 1] = harmonic_mean / root_mean_square

    relative_increments = np.zeros(candidate_limit - 1)
    for index in range(candidate_limit - 1):
        increase = flatness[index + 1] - flatness[index]
        relative_increments[index] = increase / flatness[index]

    estimated_count = None
    for count in range(1, candidate_limit - 1):
        first_increment = relative_increments[count - 1]
        second_increment = relative_increments[count]
        if max(first_increment, second_increment) < epsilon:
            estimated_count = count
            break

    if estimated_count is None:
        return None, np.empty(0)

    # Step 3: Estimate Doppler shifts from the signal subspace.
    signal_subspace = left_vectors[:, :estimated_count]
    upper_subspace = signal_subspace[:-1, :]
    lower_subspace = signal_subspace[1:, :]

    # Solve upper_subspace @ rotation_matrix = lower_subspace in least squares.
    rotation_matrix, _, _, _ = np.linalg.lstsq(upper_subspace, lower_subspace, rcond=None)
    eigenvalues = np.linalg.eigvals(rotation_matrix)
    frequencies = np.angle(eigenvalues) / (2 * np.pi * sample_interval)
    # Frequency order is local to this satellite.
    frequencies = np.sort(frequencies)
    return estimated_count, frequencies
