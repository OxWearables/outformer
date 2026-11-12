from pathlib import Path
from pprint import pp

import hydra
import numpy as np
import pandas as pd
import wandb
from omegaconf import DictConfig, OmegaConf

from outdoorlight.constants import *
from outdoorlight.prep_light_dataset import process_capture24_light
from outdoorlight.train_val import train_val_model
from outdoorlight.utils import (
    create_run_dir,
    flatten,
    flatten_one_level,
    flatten_summary,
    save_config_run_dir,
    unflatten,
)

FLAT_SEP = "."


@hydra.main(version_base=None, config_path=str(CFG_DIR), config_name="scaling.yaml")
def main(cfg: DictConfig):
    """
    - Load in C24 data (labelled AX3 data), and ELSA data
    - Identify which data-set is going to be the source and which the target
    - Identify whether to train on synthetic data or manually labelled data
    - Subsample N participants data from the src data-set and train the model
    - Assess the performance on the unseen participants
        - Same src: synthetic, manually labelled
        - Target: synthetic, manually labelled
    - Save the per-participant metrics labelling which data-set + annotation they came from

    """
    # Convert to dict
    cfg = OmegaConf.to_container(cfg, resolve=True)
    pp(cfg)

    search_space = cfg.pop("parameters")  # pop the search space from the config

    flat_search_space = flatten_one_level(
        search_space, sep=FLAT_SEP
    )  # search space is grouped by data and model parameters

    sweep_cfg = {
        "method": cfg.pop("method"),
        "metric": cfg.pop("metric"),
        "parameters": flat_search_space,
    }

    # Set up the sweep
    sweep_id = wandb.sweep(sweep=sweep_cfg, project=cfg.pop("project_name"))

    # Start the agent
    flat_default_cfg = flatten(cfg, sep=FLAT_SEP)  # flatten the config
    wandb.agent(
        sweep_id=sweep_id,
        function=lambda: run(flat_default_cfg),
        count=100,  # max sweeps
    )  # run the agent with the config


def run(flat_default_cfg: dict):
    """
    Starts a cross-validation run with the given configuration.
    WandB does not support nested configs, so we pass in the default config flattened,
    and then have to unflatten it again.
    """
    with wandb.init():
        flat_run_cfg = wandb.config  # get the overrides

        # compose the run config with the default config and the overrides
        defaults = {k: v for k, v in flat_default_cfg.items() if k not in flat_run_cfg}
        flat_run_cfg.setdefaults(
            defaults
        )  # update the run config with the values from default_cfg, and log them to wandb

        # Finally, unflatten the config
        run_cfg = unflatten(flat_run_cfg, sep=FLAT_SEP)

        # Create run dir to save model checkpoints, and training steps metrics
        run_dir = create_run_dir(base_dir=SCALING_DIR)

        # Sort out model size
        model_cfg = run_cfg["model"]
        model_cfg["model_dim"] = model_cfg["num_layers"] * 128
        model_cfg["dim_feedforward"] = model_cfg["num_layers"] * 128

        # Create data-sets ====================================
        data_params = run_cfg["data"]
        train_set = data_params.pop("train_set")
        label_set = data_params.pop("label_set")
        prop = None
        if "prop_participants" in data_params.keys():
            prop = data_params.pop("prop_participants")
        n_part = None
        if "num_participants" in data_params.keys():
            n_part = data_params.pop("num_participants")

        c24_dfs = process_capture24_light(dataset=C24, **data_params)
        c24_vlm = c24_dfs.dev_df
        c24_man = c24_dfs.test_df

        elsa_dfs = process_capture24_light(dataset=ELSA, **data_params)
        elsa_vlm = elsa_dfs.dev_df
        elsa_man = elsa_dfs.test_df
        # add 1000 to participant ids so they don't get confused with the c24 ids
        elsa_vlm[ID] = elsa_vlm[ID] + 1000
        elsa_man[ID] = elsa_man[ID] + 1000

        # seed
        seed = None  # setting this to a number means the same participants always get sampled which is not good

        if train_set == ELSA:
            if label_set == MANUAL:
                # make training set ELSA manual - select prop participants
                train_df, seen_pop_seen_labels = sample_prop(
                    df=elsa_man, prop=prop, n_part=n_part, seed=seed
                )

                # validaiton data: unseen ELSA manual, ELSA vlm, C24 vlm, C24 manual
                seen_pop_unseen_labels = elsa_vlm
                unseen_pop_vlm_labels = c24_vlm
                unseen_pop_man_labels = c24_man

            else:
                # make training set ELSA vlm - select prop participants
                train_df, seen_pop_seen_labels = sample_prop(
                    df=elsa_vlm, prop=prop, n_part=n_part, seed=seed
                )

                # validation data: unseen ELSA vlm, ELSA manual, C24 vlm, C24 manual
                seen_pop_unseen_labels = elsa_man
                unseen_pop_vlm_labels = c24_vlm
                unseen_pop_man_labels = c24_man

        else:
            if label_set == MANUAL:
                # make training set C24 manual - select prop participants
                train_df, seen_pop_seen_labels = sample_prop(
                    df=c24_man, prop=prop, n_part=n_part, seed=seed
                )

                # validation data: unseen C24 manual, C24 vlm, ELSA vlm, ELSA manual
                seen_pop_unseen_labels = c24_vlm
                unseen_pop_vlm_labels = elsa_vlm
                unseen_pop_man_labels = elsa_man

            else:
                # make training set C24 vlm - select prop participants
                train_df, seen_pop_seen_labels = sample_prop(
                    df=c24_vlm, prop=prop, n_part=n_part, seed=seed
                )

                # validation data: unseen C24 vlm, C24 manual, ELSA vlm, ELSA manaul
                seen_pop_unseen_labels = c24_man
                unseen_pop_vlm_labels = elsa_vlm
                unseen_pop_man_labels = elsa_man

        pred_df = pd.concat(
            [
                seen_pop_seen_labels,
                seen_pop_unseen_labels,
                unseen_pop_vlm_labels,
                unseen_pop_man_labels,
            ]
        )

        # Train
        part_metrics, _ = train_val_model(
            train_data=train_df,
            val_data=seen_pop_seen_labels,
            pred_data=pred_df,
            model_params=model_cfg,
            run_dir=run_dir,
            disable_log=run_cfg["disable_log"],
        )
        results_df = pd.DataFrame(part_metrics)

        # Label participant splits
        df_splits = {
            "seen_pop_seen_labels": seen_pop_seen_labels,
            "seen_pop_unseen_labels": seen_pop_unseen_labels,
            "unseen_pop_vlm_labels": unseen_pop_vlm_labels,
            "unseen_pop_man_labels": unseen_pop_man_labels,
        }

        results_df["split"] = "Unseen population, manual labels"
        for name, df in df_splits.items():
            sub_ids = results_df[ID].isin(df[ID].unique())
            results_df.loc[sub_ids, "split"] = name

            print(name)
            subset = results_df[sub_ids]

            summary_df = (
                subset.drop(columns=[ID, "split"])
                .apply(lambda x: x.dropna().quantile([0, 0.25, 0.5, 0.75, 1]))
                .T
            )
            print(summary_df.to_markdown())

            # Log summary statistics to wandb
            if not run_cfg["disable_log"]:
                wandb.log(flatten_summary(summary_df, prefix=f"metrics/{name}"))

        # Save to output directory
        save_config_run_dir(cfg=dict(flat_run_cfg), run_dir=run_dir)
        results_df.to_csv(run_dir / PART_METRICS_CSV, index=False)


def sample_prop(df, prop=None, n_part=None, seed=None):
    """
    Samples a proportion or number of participants from a pandas dataframe.
    """
    uni_part = df[ID].unique()
    if n_part is None:
        if prop is None:
            raise ValueError("Prop or n_part must be defined!")
        n_part = round(len(uni_part) * prop)
    else:
        n_part = min(len(uni_part), n_part)

    rng = np.random.default_rng(seed=seed)
    train_ids = rng.choice(uni_part, size=n_part, replace=False)
    train_mask = df[ID].isin(train_ids)

    return (df[train_mask].copy(), df[~train_mask].copy())


if __name__ == "__main__":
    main()
