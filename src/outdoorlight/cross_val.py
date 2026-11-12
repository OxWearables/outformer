"""
Do k-fold cross validation on the outdoor light dev data for a particular model.
"""

from pathlib import Path
from pprint import pp

import hydra
import pandas as pd
from lightning import seed_everything
from omegaconf import DictConfig, OmegaConf
from sklearn.model_selection import GroupKFold
from tqdm import tqdm

import wandb
from outdoorlight.constants import *
from outdoorlight.prep_light_dataset import process_capture24_light
from outdoorlight.train_val import train_val_model
from outdoorlight.utils import (
    create_run_dir,
    flatten,
    flatten_summary,
    save_config_run_dir,
)


@hydra.main(version_base=None, config_path=str(CFG_DIR), config_name="cross_val.yaml")
def main(cfg: DictConfig):
    # Print out the config
    pp(OmegaConf.to_container(cfg, resolve=True))

    # Flat version of the config for logging
    flat_cfg = flatten(cfg)
    run_dir = create_run_dir()
    # Start wandb if not disabled
    if not cfg.disable_log:
        wandb.init(
            project=cfg.project_name,
            name=cfg.run_name,
            config=flat_cfg,
        )

    # Run cross-validation
    results_df = cross_val(
        data_params=cfg.data,
        model_params=cfg.model,
        run_dir=run_dir,
        k_folds=cfg.k_folds,
        seed=cfg.seed,
        disable_log=cfg.disable_log,
    )

    # Save to output directory
    save_config_run_dir(flat_cfg, run_dir=run_dir)
    results_df.to_csv(run_dir / PART_METRICS_CSV, index=False)

    print("Five number summary across participants:")
    # for all of columns excep id and fold, calculate 5 number summary, excluding NaN values
    summary_df = (
        results_df.drop(columns=["id", "fold"])
        .apply(lambda x: x.dropna().quantile([0, 0.25, 0.5, 0.75, 1]))
        .T
    )
    print(summary_df.to_markdown())

    # Log summary statistics to wandb
    if not cfg.disable_log:
        wandb.log(flatten_summary(summary_df, prefix="metrics"))


def cross_val(
    data_params: DictConfig,
    model_params: DictConfig,
    run_dir: Path,
    k_folds: int,
    seed: int = 42,
    disable_log: bool = False,
):
    # 0. Set the seed
    seed_everything(seed)

    # 1. Load and prepare the data
    cwa_data = process_capture24_light(
        **data_params,
    )

    dev_data = cwa_data.dev_df

    # 2. Set up GroupKFold so that all data for a given participant (id) is kept together.
    groups = dev_data["id"].values
    gkf = GroupKFold(n_splits=k_folds, shuffle=True, random_state=seed)

    results = []

    # 3. Iterate through folds, training on train_data and evaluating on val_data
    for fold, (train_idx, val_idx) in tqdm(
        enumerate(gkf.split(dev_data, groups=groups)), total=k_folds
    ):
        train_data = dev_data.iloc[train_idx]
        val_data = dev_data.iloc[val_idx]

        fold_dir = run_dir / f"fold_{fold}"

        fold_results, _ = train_val_model(
            train_data=train_data,
            val_data=val_data,
            model_params=model_params,
            run_dir=fold_dir,
            disable_log=disable_log,
        )
        # if fold results are an empty list, flag this because it may indicate an issue
        if not fold_results:
            print(
                f"Fold {fold} results are empty. This means that either there no valid labels in the validation data, or no valid light values, or the model failed to predict any valid labels."
            )

        for res in fold_results:
            res["fold"] = fold
        results.extend(fold_results)

    # if all results are empty, flag this because it may indicate an issue
    if not results:
        print("No valid results!")
        return None

    results_df = pd.DataFrame(results)

    return results_df


if __name__ == "__main__":
    main()
