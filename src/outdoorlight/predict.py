from pathlib import Path
from pprint import pp

import hydra
import pandas as pd
from lightning import seed_everything
from omegaconf import DictConfig, OmegaConf
from sklearn.model_selection import GroupShuffleSplit

import wandb
from outdoorlight.constants import *
from outdoorlight.prep_light_dataset import (
    process_capture24_light,
)
from outdoorlight.train_val import train_val_model
from outdoorlight.utils import (
    create_run_dir,
    flatten,
    flatten_summary,
    save_config_run_dir,
)


@hydra.main(version_base=None, config_path=str(CFG_DIR), config_name="predict.yaml")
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
    run_dir = create_run_dir(base_dir=PREDICT_DIR)

    results_df, preds_df = train_val_predict(
        data_params=cfg.data,
        model_params=cfg.model,
        run_dir=run_dir,
        val_split=cfg.val_split,
        seed=cfg.seed,
        disable_log=cfg.disable_log,
    )

    # Save the things
    save_config_run_dir(cfg=dict(flat_cfg), run_dir=run_dir)
    results_df.to_csv(run_dir / PRED_METRICS_CSV, index=False)
    preds_df.to_pickle(run_dir / PREDS_PKL)

    # Display this for each different split.
    print("Five number summary across participants:")
    for split in results_df["split"].unique():
        print(f"Split: {split}==========")
        mask = results_df["split"] == split
        summary_df = (
            results_df[mask]
            .drop(columns=[ID, "split"])
            .apply(lambda x: x.dropna().quantile([0, 0.25, 0.5, 0.75, 1]))
            .T
        )
        print(summary_df.to_markdown())

        if not cfg.disable_log:
            wandb.log(flatten_summary(summary_df, prefix=f"metrics/{split}"))


def train_val_predict(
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
    seen_pop = data_params["dataset"]
    unseen_pop = ELSA if seen_pop == C24 else C24
    seen_data = process_capture24_light(**data_params)
    data_params["dataset"] = unseen_pop
    unseen_data = process_capture24_light(**data_params)

    dev_data = seen_data.dev_df
    test_data = seen_data.test_df
    unseen_dev_data = unseen_data.dev_df
    unseen_test_data = unseen_data.test_df
    # add 1000 to participant ids so they don't get confused with the train ids
    unseen_dev_data[ID] = unseen_dev_data[ID] + 1000
    unseen_test_data[ID] = unseen_test_data[ID] + 1000

    # maybe give it a split column?
    test_data["split"] = "seen_pop_test"
    unseen_dev_data["split"] = "unseen_pop_dev"
    unseen_test_data["split"] = "unseen_pop_test"

    pred_df = pd.concat([test_data, unseen_dev_data, unseen_test_data])

    # 2. Split keeping each participant in either train or val
    groups = dev_data[ID].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    train_idx, val_idx = next(splitter.split(dev_data, groups=groups))

    train_data = dev_data.iloc[train_idx]
    val_data = dev_data.iloc[val_idx]

    # 3. Train and evaluate
    part_metrics, preds = train_val_model(
        train_data=train_data,
        val_data=val_data,
        pred_data=pred_df,
        model_params=model_params,
        run_dir=run_dir,
        disable_log=disable_log,
    )

    # 4. Untangle the predictions on the seen test set, and the unseen dev and test sets
    results_df = pd.DataFrame(part_metrics)

    # Label participant splits
    df_splits = {
        "seen_pop_test": test_data,
        "unseen_pop_dev": unseen_dev_data,
        "unseen_pop_test": unseen_test_data,
    }

    results_df["split"] = ""
    for name, df in df_splits.items():
        sub_ids = results_df[ID].isin(df[ID].unique())
        results_df.loc[sub_ids, "split"] = name

    return results_df, preds


if __name__ == "__main__":
    main()
