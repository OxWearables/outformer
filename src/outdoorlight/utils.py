import hashlib
import json
import os
import random
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from scipy.stats import mode

import wandb
from outdoorlight.constants import HPARAMS_JSON, RESULT_DIR


def config_hash(cfg: Dict, exclude_keys: list = None) -> str:
    """
    Create a unique filepath based on a configuration dictionary.
    """
    # Create a unique identifier based on the configuration dictionary
    cfg = {k: cfg[k] for k in sorted(cfg.keys())}
    if exclude_keys:
        for key in exclude_keys:
            cfg.pop(key, None)
    return hashlib.md5(str(cfg).encode()).hexdigest()


def get_hydra_output_dir():
    """
    Get the hydra output directory.
    """
    return HydraConfig.get().runtime.output_dir


def save_config_hydra(cfg: Dict):
    """
    Save the configuration to the Hydra output directory.
    """
    hydra_dir = get_hydra_output_dir()
    save_config_run_dir(cfg=cfg, run_dir=hydra_dir)


def save_config_run_dir(cfg: Dict, run_dir: Path):
    """
    Saves the given config to the supplied run_dir as a json file.
    """
    try:
        os.makedirs(run_dir, exist_ok=True)
        path = os.path.join(run_dir, HPARAMS_JSON)
        with open(path, "w") as f:
            json.dump(cfg, f, indent=4)
    except Exception as e:
        print(f"Failed to save config: {e}")


def create_run_dir(
    max_retries: int = 5,
    sleep_range: Tuple[float] = (0.1, 0.5),
    base_dir: Path = RESULT_DIR,
):
    """
    Create a time-stamped directory to save artifacts from a run.
    """
    for attempt in range(max_retries):
        time.sleep(random.uniform(*sleep_range))  # Wait a bit before each try
        time_now = datetime.now().strftime("%Y-%m-%d/%H-%M-%S")
        run_dir = base_dir / time_now

        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            continue

    raise RuntimeError(
        f"Failed to create a unique run directory after {max_retries} attempts."
    )


def flatten_summary(df, prefix="metrics"):
    """
    Convenience function to flatten a DataFrame of summary statistics for logging to wandb.
    """
    quantile_names = {0.0: "min", 0.25: "q1", 0.5: "median", 0.75: "q3", 1.0: "max"}

    log_dict = {}
    for metric, row in df.iterrows():
        for quantile, value in row.items():
            name = quantile_names.get(quantile, f"q{quantile:.2f}")
            key = f"{prefix}/{metric}/{name}"
            log_dict[key] = value
    return log_dict


def flatten(data, parent_key: str = "", sep: str = "/") -> Dict:
    """
    Flatten a nested dictionary or list into a flat dictionary.
    """
    if OmegaConf.is_config(data):  # handles DictConfig and ListConfig
        data = OmegaConf.to_container(data, resolve=True)

    items = []
    if isinstance(data, Mapping):
        for k, v in data.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
            items.extend(flatten(v, new_key, sep=sep).items())
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        for i, v in enumerate(data):
            new_key = f"{parent_key}{sep}{i}" if parent_key else str(i)
            items.extend(flatten(v, new_key, sep=sep).items())
    else:
        items.append((parent_key, data))
    return dict(items)


def flatten_one_level(data, sep: str = "/") -> Dict:
    """
    Flatten only the first level of a nested dictionary.
    Nested values beyond the first level are left as-is.

    Example:
    {"a": {"b": {"c": 1}}, "d": {"e": {"f": 2}}, "g": 3}
    -> {"a.b": {"c": 1}, "d.e": {"f": 2}, "g": 3}
    """
    if OmegaConf.is_config(data):  # handles DictConfig and ListConfig
        data = OmegaConf.to_container(data, resolve=True)

    flat_dict = {}

    if isinstance(data, Mapping):
        for k1, v1 in data.items():
            if isinstance(v1, Mapping):
                for k2, v2 in v1.items():
                    new_key = f"{k1}{sep}{k2}"
                    flat_dict[new_key] = v2
            else:
                flat_dict[k1] = v1
    else:
        raise ValueError("Input must be a dictionary-like structure.")

    return flat_dict


def unflatten(flat_dict, sep: str = "/") -> Dict:
    """
    Reconstruct a nested dictionary or list from a flat dictionary.
    Supports keys using a separator (e.g. 'model/layers/0/units').
    """
    result = {}

    for flat_key, value in flat_dict.items():
        parts = flat_key.split(sep)
        current = result

        for i, part in enumerate(parts):
            # Check if the part is an integer (list index)
            if part.isdigit():
                part = int(part)

            # Determine if we are at the final key
            if i == len(parts) - 1:
                if isinstance(part, int):
                    # If current is not a list, convert it
                    if not isinstance(current, list):
                        current_items = []
                        current.update({i: v for i, v in enumerate(current_items)})
                        current = current_items
                    # Resize list if necessary
                    while len(current) <= part:
                        current.append(None)
                    current[part] = value
                else:
                    current[part] = value
            else:
                next_part = parts[i + 1]
                is_next_index = next_part.isdigit()

                if isinstance(part, int):
                    # Ensure current is a list
                    if not isinstance(current, list):
                        new_list = []
                        if isinstance(current, dict):
                            # Edge case: converting from dict to list
                            current.clear()
                        current = new_list
                    while len(current) <= part:
                        current.append({} if not is_next_index else [])
                    if current[part] is None:
                        current[part] = {} if not is_next_index else []
                    current = current[part]
                else:
                    if part not in current:
                        current[part] = {} if not is_next_index else []
                    current = current[part]

    return result


def aggregate_strided_predictions(preds, times, ids):
    """
    Aggregate overlapping stride window predictions by taking the mode for each (id, time).

    Args:
        preds (np.ndarray): predictions.
        times (np.ndarray): timestamps corresponding to predictions.
        ids (np.ndarray): sample ids.

    Returns:
        pd.DataFrame: aggregated results with columns ['id', 'time', 'prediction'].
    """
    # Build a DataFrame
    df = pd.DataFrame(
        {
            "id": ids,
            "time": times,
            "prediction": preds,
        }
    )

    # Group by id and time, take mode
    def mode_func(x):
        m = mode(x, keepdims=False)
        return m.mode

    aggregated = df.groupby(["id", "time"])["prediction"].agg(mode_func).reset_index()

    return aggregated


def spread_label_time(
    labels: np.ndarray,
    times: np.ndarray,
    max_left_secs: int = 0,
    max_right_secs: int = 0,
):
    """
    Given an np.ndarray of str/int labels and datetime64 times, create label segments with start_times and end_times.

    If two consecutive labels are the same and their boundaries overlap, the labels are merged into one segment.

    Otherwise, for distinct neighbouring labels, we try take at average between their times.
    """
    if len(times) == 0:
        return labels, times, times

    if not np.all(times[:-1] <= times[1:]):
        raise ValueError("Input `times` must be sorted in ascending order.")

    d_left = np.timedelta64(max_left_secs, "s")
    d_right = np.timedelta64(max_right_secs, "s")

    # Initial segment bounds
    merged_labels = []
    merged_starts = [times[0] - d_left]
    merged_ends = []

    for i in range(len(labels) - 1):
        current_label = labels[i]
        next_label = labels[i + 1]

        cl_end = times[i] + d_right
        nl_start = times[i + 1] - d_left

        if current_label == next_label:
            if cl_end < nl_start:
                merged_labels.append(current_label)
                merged_ends.append(cl_end)
                merged_starts.append(nl_start)
            else:  # overlapping
                continue
        else:  # different labels
            if cl_end < nl_start:
                merged_labels.append(current_label)
                merged_ends.append(cl_end)
                merged_starts.append(nl_start)
            else:  # overlapping
                avg = nl_start + (cl_end - nl_start) / 2
                change = min(avg, times[i + 1])
                change = max(change, times[i])
                merged_labels.append(current_label)
                merged_ends.append(change)
                merged_starts.append(change)
    merged_ends.append(times[-1] + d_right)
    merged_labels.append(labels[-1])

    # Convert to arrays
    labels = np.array(merged_labels)
    start_times = np.array(merged_starts)
    end_times = np.array(merged_ends)

    return labels, start_times, end_times
