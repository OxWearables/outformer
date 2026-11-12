from pathlib import Path
from pprint import pp
from typing import Dict, List

import hydra
import numpy as np
import pandas as pd
from lightning import seed_everything
from omegaconf import DictConfig, OmegaConf
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils import resample

import wandb
from outdoorlight.constants import *
from outdoorlight.features import get_feature_names
from outdoorlight.metrics import compute_metrics
from outdoorlight.models.kmeans import KMeansOutdoor
from outdoorlight.models.logistic import LogisticOutdoor
from outdoorlight.models.outformer import train_val_outformer
from outdoorlight.models.rf import RFOutdoor
from outdoorlight.models.smoothing import mode_smoothing
from outdoorlight.prep_light_dataset import (
    outdoor_label_encoder,
    process_capture24_light,
)
from outdoorlight.utils import (
    create_run_dir,
    flatten,
    flatten_summary,
    save_config_run_dir,
)


@hydra.main(version_base=None, config_path=str(CFG_DIR), config_name="train_val.yaml")
def main(cfg: DictConfig):
    # Print config
    pp(OmegaConf.to_container(cfg, resolve=True))

    # Flatten config for logging
    flat_cfg = flatten(cfg)

    if not cfg.disable_log:
        wandb.init(
            project=cfg.project_name,
            name=cfg.run_name,
            config=flat_cfg,
        )

    # Run single train-validation split
    run_dir = create_run_dir()

    results_df = train_val(
        data_params=cfg.data,
        model_params=cfg.model,
        run_dir=run_dir,
        val_split=cfg.val_split,
        seed=cfg.seed,
        disable_log=cfg.disable_log,
    )

    # Save output
    results_df.to_csv(run_dir / PART_METRICS_CSV, index=False)

    print("Five number summary across participants:")
    summary_df = (
        results_df.drop(columns=[ID])
        .apply(lambda x: x.dropna().quantile([0, 0.25, 0.5, 0.75, 1]))
        .T
    )
    print(summary_df.to_markdown())

    if not cfg.disable_log:
        wandb.log(flatten_summary(summary_df, prefix="metrics"))


def train_val(
    data_params: DictConfig,
    model_params: DictConfig,
    run_dir: Path,
    val_split: float = 0.2,
    seed: int = 42,
    disable_log: bool = True,
):
    # 0. Set the seed
    seed_everything(seed)

    # 1. Load and prepare the data
    cwa_data = process_capture24_light(**data_params)
    dev_data = cwa_data.dev_df

    # 2. Split using grouped logic (keep same participant in either train or val)
    groups = dev_data[ID].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    train_idx, val_idx = next(splitter.split(dev_data, groups=groups))

    train_data = dev_data.iloc[train_idx]
    val_data = dev_data.iloc[val_idx]

    # 3. Train and evaluate
    results, _ = train_val_model(
        train_data=train_data,
        val_data=val_data,
        model_params=model_params,
        run_dir=run_dir,
        disable_log=disable_log,
    )

    if not results:
        print("No valid results in train-val split!")
        return pd.DataFrame()

    # No fold column here, but we keep id for summarization
    results_df = pd.DataFrame(results)
    return results_df


def train_val_model(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    model_params: DictConfig,
    run_dir: Path,
    disable_log: bool = True,
    pred_data: pd.DataFrame | None = None,
) -> List[Dict]:
    """
    Trains a model on train_data and evaluates on val_data.
    Returns a list of dictionaries with per-participant performance metrics.

    Expected train_data and val_data have the following columns:
      - id
      - time
      - light (float values)
      - outdoor_label (e.g. 0 for indoor, 1 for outdoor, with other codes for uncodeable/undefined)

    Note: Only rows with outdoor_label in [0, 1] are used for computing the f1 and kappa scores.
    """

    # If there is not a distinct prediction data-set, then just use the val_data
    if pred_data is None:
        pred_data = val_data

    # ============= 0. Optionally, resample the training data-set to address the class imbalance
    if model_params.get("upsample_minority", False):
        out_int = outdoor_label_encoder().transform([OUTDOOR])[0]
        # find the indices of the windows with at least one outdoor label
        if isinstance(train_data[OUT_LAB].iloc[0], np.ndarray):
            minority_class_mask = train_data[OUT_LAB].apply(
                lambda array: np.any(array == out_int)
            )
        else:
            minority_class_mask = train_data[OUT_LAB] == out_int
        train_idx = np.arange(len(train_data), dtype=int)
        minority_idx = train_idx[minority_class_mask]
        majority_idx = train_idx[~minority_class_mask]

        upsample_min_idx = resample(
            minority_idx,
            n_samples=len(majority_idx),
        )
        upsample_idx = np.concatenate((majority_idx, upsample_min_idx))
        np.random.default_rng().shuffle(upsample_idx)

        train_data = train_data.iloc[upsample_idx]

        if not isinstance(train_data[OUT_LAB].iloc[0], np.ndarray):
            outdoor_count = (train_data[OUT_LAB] == out_int).sum()
            non_outdoor_count = (train_data[OUT_LAB] != out_int).sum()
            print("Resampled counts:")
            print(f"Outdoor instances: {outdoor_count}")
            print(f"Non-outdoor instances: {non_outdoor_count}")
        else:
            # Count how many windows contain at least one outdoor label
            is_outdoor = train_data[OUT_LAB].apply(lambda arr: np.any(arr == out_int))
            print("Resampled counts:")
            print("Outdoor windows:", is_outdoor.sum())
            print("Non-outdoor windows:", (~is_outdoor).sum())

    # ===============1. Train model on train_data and make predictions on val_data
    y_pred = None
    model_name = model_params.get("model", None)
    if model_name == "majority_class":
        y_pred = np.zeros_like(
            pred_data[OUT_LAB].values
        )  # predict all as indoor i.e. 0

    elif model_name == "kmeans":
        # Get the light values
        light_feat = get_feature_names([model_params.get("light_feat", LIGHT)])[0]

        light_train = train_data[light_feat].to_numpy()
        light_val = pred_data[light_feat].to_numpy()

        model = KMeansOutdoor(
            n_clusters=model_params.get("n_clusters", 4),
            per_participant=model_params.get("per_participant", False),
            n_init=model_params.get("n_init", 10),
            tol=model_params.get("tol", 1e-4),
            max_iter=model_params.get("max_iter", 300),
            algorithm=model_params.get("algorithm", "lloyd"),
        )

        # Fit the model on the training data
        model.fit(light_train)

        # Predict on the prediction data (pass participant ids for per-participant prediction if needed)
        y_pred = model.predict(light_val, pred_data[ID].to_numpy())

    elif model_name == "logistic":
        # get data

        # sort out features in case it is a boolean dict.
        feats = get_feature_names(model_params.get("feats", [LIGHT]))
        X_train = train_data[feats].to_numpy()
        y_train = train_data[OUT_LAB].to_numpy()
        X_pred = pred_data[feats].to_numpy()

        # init model
        model = LogisticOutdoor(
            standard_scaler=model_params.get("standard_scaler", True),
            interactions=model_params.get("interactions", False),
            decision_threshold=model_params.get("decision_threshold", None),
            penalty=model_params.get("penalty", "l2"),
            dual=model_params.get("dual", False),
            tol=model_params.get("tol", 0.0001),
            C=model_params.get("C", 1.0),
            fit_intercept=model_params.get("fit_intercept", True),
            intercept_scaling=model_params.get("intercept_scaling", 1.0),
            solver=model_params.get("solver", "lbfgs"),
            max_iter=model_params.get("max_iter", 100),
            l1_ratio=model_params.get("l1_ratio", None),
        )

        # Fit the model
        model.fit(X=X_train, y=y_train)

        # Predict on prediction data
        y_pred = model.predict(X=X_pred)

    elif model_name == "rf":
        # get data
        feats = get_feature_names(model_params.get("feats", [LIGHT]))
        X_train = train_data[feats].to_numpy()
        y_train = train_data[OUT_LAB].to_numpy()
        X_pred = pred_data[feats].to_numpy()

        # init model
        model = RFOutdoor(
            standard_scaler=model_params.get("standard_scaler", True),
            n_estimators=model_params.get("n_estimators", 100),
            criterion=model_params.get("criterion", "gini"),
            max_depth=model_params.get("max_depth", 20),  # Limit the depth of the tree
            min_samples_leaf=model_params.get(
                "min_samples_leaf", 0.05
            ),  # Each leaf should have at least 5% of the samples
            max_features=model_params.get("max_features", "sqrt"),
            class_weight=model_params.get("class_weight", "balanced_subsample"),
            n_jobs=model_params.get("n_jobs", 20),
        )

        # Fit the model
        model.fit(X=X_train, y=y_train)

        # Predict validation data
        y_pred = model.predict(X=X_pred)

    elif model_name == "outformer":
        # Very involved implementation...
        y_pred = train_val_outformer(
            train_data=train_data,
            val_data=val_data,
            pred_data=pred_data,
            model_params=model_params,
            run_dir=run_dir,
            disable_log=disable_log,
        )

    else:
        raise ValueError(f"Unsupported model type: {model_name}")

    if y_pred is None:
        raise ValueError(
            "The model did not return any predictions. Please check the model implementation."
        )

    # =========================== 2. Flatten predictions
    ids = pred_data[ID].to_numpy()
    times = pred_data[TIME].to_numpy()
    y_true = pred_data[OUT_LAB].to_numpy()

    # if we are working with windows, then we first need to flatten all the arrays
    if y_pred.ndim == 2:
        window_len = len(y_true[0])
        flat = lambda x: np.stack(x).flatten()
        y_true = flat(y_true)
        times = flat(times)
        # expand ids to the window shape
        ids = np.repeat(ids[:, np.newaxis], window_len, axis=1)
        ids = ids.flatten()
        # y_pred is already a 2d array
        y_pred = y_pred.flatten()

    # check everything is the same flat shape
    assert y_pred.ndim == 1
    assert ids.shape == times.shape == y_true.shape == y_pred.shape

    # ======================= 3. Optionally apply smoothing
    if model_params.get("mode_smoothing", False):
        y_pred = mode_smoothing(
            times=times,
            ids=ids,
            values=y_pred,
            half_window_secs=model_params.get("smoothing_half_window_secs", 30),
        )

    # ======================= 4. Compute validation performance
    pred_results = compute_metrics(y_true, y_pred, ids, times)

    # ============ make a dataframe of the predictions
    pred_df = pd.DataFrame(
        {
            ID: ids,
            TIME: times,
            PRED_OUT_LAB: y_pred,
            OUT_LAB: y_true,
        }
    )

    return pred_results, pred_df


if __name__ == "__main__":
    main()
