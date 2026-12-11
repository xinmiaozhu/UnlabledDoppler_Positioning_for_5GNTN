"""Algorithm 2: joint Doppler matching and UE positioning."""

import numpy as np
from scipy.optimize import differential_evolution, linear_sum_assignment

from signal_model import EARTH_RADIUS, WAVELENGTH, latlon_to_ecef, theoretical_doppler


def fuse_counts(local_counts):
    """Return the most frequent local count, choosing the larger count in a tie."""
    best_count = 0
    highest_frequency = 0

    for candidate in local_counts:
        frequency = 0
        for local_count in local_counts:
            if local_count == candidate:
                frequency = frequency + 1

        if frequency > highest_frequency:
            best_count = candidate
            highest_frequency = frequency
        elif frequency == highest_frequency and candidate > best_count:
            best_count = candidate

    return int(best_count)


def matching_loss(predictions, measurements):
    """Sum squared frequency residuals over matched UE-measurement pairs.

    predictions has shape (S, user_count). Each satellite can report a
    different number of measurements, including zero.
    """
    total_loss = 0.0
    satellite_count = len(predictions)
    user_count = predictions.shape[1]

    for satellite in range(satellite_count):
        measured = measurements[satellite]
        measurement_count = len(measured)
        if measurement_count == 0:
            continue

        # Build the squared-error matrix for this satellite.
        cost_matrix = np.zeros((user_count, measurement_count))
        for user in range(user_count):
            for measurement in range(measurement_count):
                difference = predictions[satellite, user] - measured[measurement]
                cost_matrix[user, measurement] = difference ** 2

        # Pad the shorter dimension with equal-cost dummy entries.
        matrix_size = max(user_count, measurement_count)
        padding_cost = np.max(cost_matrix) + 1
        padded_matrix = np.full((matrix_size, matrix_size), padding_cost)
        padded_matrix[:user_count, :measurement_count] = cost_matrix

        # Only assignments within the original matrix contribute to the loss.
        row_indices, column_indices = linear_sum_assignment(padded_matrix)
        for index in range(matrix_size):
            user = row_indices[index]
            measurement = column_indices[index]
            if user < user_count and measurement < measurement_count:
                total_loss = total_loss + cost_matrix[user, measurement]

    return float(total_loss)


def positioning_objective(coordinates, measurements, satellite_positions,
                          satellite_velocities, user_count, wavelength, earth_radius):
    """Evaluate one candidate set of UE latitudes and longitudes."""
    candidate_latlon = coordinates.reshape(user_count, 2)
    candidate_positions = latlon_to_ecef(candidate_latlon, earth_radius)
    predicted_frequencies = theoretical_doppler(
        satellite_positions, satellite_velocities, candidate_positions, wavelength)
    loss = matching_loss(predicted_frequencies, measurements)
    return loss


def estimate_positions(measurements, satellite_positions, satellite_velocities,
                       user_count, search_region, wavelength=WAVELENGTH,
                       earth_radius=EARTH_RADIUS, popsize=30, generations=299,
                       mutation=0.7, crossover=0.9, tol=0.0, seed=2033):
    """Estimate ground positions as a (user_count, 3) ECEF array in meters.

    search_region specifies latitude and longitude bounds in degrees.
    Each of the three DE runs uses a fresh population within these bounds.
    """
    # Step 1: Assign latitude and longitude bounds to each candidate UE.
    bounds = []
    for user in range(user_count):
        bounds.append(search_region[0])
        bounds.append(search_region[1])

    # Step 2: Evaluate each candidate with positioning_objective.
    objective_arguments = (measurements, satellite_positions, satellite_velocities,
                           user_count, wavelength, earth_radius)

    # Step 3: Run DE three times and retain the lowest matching loss.
    best_loss = np.inf
    for restart in range(3):
        run_seed = seed + restart
        random_generator = np.random.default_rng(run_seed)
        result = differential_evolution(
            func=positioning_objective,
            bounds=bounds,
            args=objective_arguments,
            strategy='best1bin',
            popsize=popsize,
            maxiter=generations,
            mutation=mutation,
            recombination=crossover,
            tol=tol,
            atol=0,
            polish=False,
            init='latinhypercube',
            seed=random_generator,
            updating='immediate',
            workers=1,
        )

        if result.fun < best_loss:
            best_loss = result.fun
            best_coordinates = result.x.copy()

    estimated_latlon = best_coordinates.reshape(user_count, 2)
    estimated_positions = latlon_to_ecef(estimated_latlon, earth_radius)
    return estimated_positions
