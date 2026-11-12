from collections import Counter

import numpy as np
from tqdm import tqdm


def mode_smoothing(
    times: np.ndarray, ids: np.ndarray, values: np.ndarray, half_window_secs: int = 60
):
    """
    Takes half_windows of
    """
    # Convert times to numpy datetime64 if they aren't already
    times = np.array(times, dtype="datetime64[ns]")
    ids = np.array(ids)
    values = np.array(values)

    # Sort by id and time
    sorted_idx = np.lexsort((times, ids))
    times = times[sorted_idx]
    ids = ids[sorted_idx]
    values = values[sorted_idx]

    smoothed_values = np.zeros(len(values), dtype=int)
    half_window = np.timedelta64(half_window_secs, "s")

    unique_ids = np.unique(ids)

    for pid in tqdm(unique_ids):
        mask = ids == pid
        group_times = times[mask]
        group_values = values[mask]
        idxs = np.where(mask)[0]

        left = 0
        right = 0
        for i in range(len(group_times)):
            current_time = group_times[i]

            # Move left pointer forward to exclude values outside the left side of the half_window
            while left < i and group_times[left] < current_time - half_window:
                left += 1

            # Move right pointer forward to include values inside the half_window
            while (
                right < len(group_times)
                and group_times[right] <= current_time + half_window
            ):
                right += 1

            half_window_values = group_values[left:right]
            mode = Counter(half_window_values).most_common(1)[0][0]
            smoothed_values[idxs[i]] = mode

    # Return the smoothed values in the original order
    unsorted_smoothed = np.empty_like(smoothed_values)
    unsorted_smoothed[sorted_idx] = smoothed_values

    return unsorted_smoothed
