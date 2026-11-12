from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

from outdoorlight.constants import *
from outdoorlight.prep_light_dataset import outdoor_label_encoder


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ids: np.ndarray,
    times: np.ndarray | None = None,
) -> List[Dict]:
    """
    Compute per-participant metrics on the validation data.

    We only consider calculate performance metrics for participants where they have
    valid labels (some portions of time could not be labeled, or had no light data).

    NaNs can arise for the following reasons:
    - precision: model did not make any outdoor predictions
    - f1 score: precision and recall are both 0
    - kappa: only one label is represented in both the true and predicted labels

    Args:
    - y_true: true outdoor labels (0: indoor, 1: outdoor, 2: uncodeable, 3: undefined)
    - y_pred: predicted outdoor labels  (0: indoor, 1: outdoor, 3: undefined)
    - ids: participant ids

    Returns:
    - results: list of dictionaries with per-participant metrics
    """
    outdoor_enc = outdoor_label_encoder()
    valid_labels = outdoor_enc.transform(DEFINED_OUTDOOR_LABELS)

    assert (
        valid_labels[0] == 0 and valid_labels[1] == 1
    )  # results assume that indoor is 0 and outdoor is 1

    # Create a mask for valid labels (only 0: indoor, and 1: outdoor are valid)
    # This excludes periods that could not be annotated, and periods of time that did not have light data.
    valid_labels_mask = np.isin(y_true, valid_labels)
    valid_pred_mask = np.isin(
        y_pred, valid_labels
    )  # some of the predictions are nan values
    valid_mask = valid_labels_mask & valid_pred_mask

    results = []
    # Compute per participant metrics on valid data
    for pid in np.unique(ids):
        pid_mask = ids == pid

        # Only consider rows for this participant that have valid labels
        mask = pid_mask & valid_mask
        if np.sum(mask) == 0:  # If there are no valid labels for this participant, skip
            continue

        y_true_pid = y_true[mask]
        y_pred_pid = y_pred[mask]

        # Compute metrics
        recall = recall_score(y_true_pid, y_pred_pid, zero_division=np.nan)
        precision = precision_score(y_true_pid, y_pred_pid, zero_division=np.nan)
        f1 = f1_score(y_true_pid, y_pred_pid, zero_division=np.nan)
        # if only one label is represented in both the true and predicted labels, the kappa score is undefined
        uni_pred = np.unique(y_pred_pid)
        uni_true = np.unique(y_true_pid)
        if len(uni_pred) == 1 and len(uni_true) == 1 and uni_pred == uni_true:
            kappa = np.nan
        else:
            kappa = cohen_kappa_score(y_true_pid, y_pred_pid, labels=[0, 1])

        # Count indoor and outdoor instances (based on true labels)
        true_indoor_count = int(np.sum(y_true_pid == 0))
        true_outdoor_count = int(np.sum(y_true_pid == 1))

        # Count predicted indoor and outdoor instances
        pred_indoor_count = int(np.sum(y_pred_pid == 0))
        pred_outdoor_count = int(np.sum(y_pred_pid == 1))

        pid_results = {
            "id": pid,
            "recall_score": recall,
            "precision_score": precision,
            "f1_score": f1,
            "cohen_kappa": kappa,
            "true_indoor_count": true_indoor_count,
            "true_outdoor_count": true_outdoor_count,
            "pred_indoor_count": pred_indoor_count,
            "pred_outdoor_count": pred_outdoor_count,
        }

        # Add time of date when the participant wore this
        if times is not None:
            times_pid = times[mask]
            start_time = times_pid[0]
            pid_results["year"] = start_time.astype("datetime64[Y]").astype(int) + 1970
            pid_results["month"] = (
                start_time.astype("datetime64[M]").astype(int) % 12 + 1
            )
            pid_results["day"] = (
                start_time.astype("datetime64[D]")
                - start_time.astype("datetime64[M]")
                + 1
            ).astype(int)

        results.append(pid_results)

    return results


def bland_altman_analysis(
    diffs: np.ndarray,
    means: np.ndarray,
    x_label: str = "Time",
    y_label: str = "Difference",
    title: str = "Bland-Altman Analysis",
    fig=None,
    ax=None,
):
    """
    Perform a Bland-Altman analysis on the differences between two methods.
    """
    mean_diff = np.mean(diffs)
    std_diff = np.std(diffs)
    upper_limit = mean_diff + 1.96 * std_diff
    lower_limit = mean_diff - 1.96 * std_diff

    if ax is None:
        fig, ax = plt.subplots()
    ax.scatter(means, diffs, color="grey", s=10)

    # mean line
    ax.axhline(mean_diff, color="r", linestyle="--")
    ax.text(
        x=max(means), y=mean_diff, s=f"mean: {mean_diff:.2f}", ha="right", va="bottom"
    )

    # upper limit
    ax.axhline(upper_limit, color="grey", linestyle="--")
    ax.text(
        x=max(means),
        y=upper_limit,
        s=f"+ 1.96 SD: {upper_limit:.2f}",
        ha="right",
        va="bottom",
    )

    ax.axhline(lower_limit, color="grey", linestyle="--")
    ax.text(
        x=max(means),
        y=lower_limit,
        s=f"- 1.96 SD: {lower_limit:.2f}",
        ha="right",
        va="bottom",
    )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label, rotation=0, ha="right")
    ax.set_title(title)

    return fig, ax
