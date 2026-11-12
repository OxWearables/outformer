from pathlib import Path
from pprint import pp

import hydra
import wandb
from omegaconf import DictConfig, OmegaConf

from outdoorlight.constants import *
from outdoorlight.cross_val import cross_val
from outdoorlight.utils import (
    create_run_dir,
    flatten,
    flatten_one_level,
    flatten_summary,
    save_config_run_dir,
    unflatten,
)

FLAT_SEP = "."


@hydra.main(
    version_base=None, config_path=str(CFG_DIR), config_name="sweep_cross_val.yaml"
)
def main(cfg: DictConfig):
    """
    W&B does not accept nested configs when doing hyperparamter tuning, so we have to flatten, and then unflatten the configs.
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

        # Sort out the outformer modalities
        model_cfg = run_cfg["model"]
        if model_cfg["model"] == "outformer":
            mod_subset = model_cfg.pop("modalities")
            # add in time
            if not model_cfg["pos_encoding_type"]:  # None or False
                mod_subset += [
                    "time_day_sin",
                    "time_day_cos",
                    "time_year_sin",
                    "time_year_cos",
                ]
            all_proj_dims = model_cfg["model_proj_dims"]
            model_proj_dims = {}
            for mod in mod_subset:
                model_proj_dims[mod] = all_proj_dims[mod]

            model_cfg["model_proj_dims"] = model_proj_dims

        # Create run dir to save model checkpoints, and training steps metrics
        run_dir = create_run_dir()
        results_df = cross_val(
            data_params=run_cfg["data"],
            model_params=model_cfg,
            run_dir=run_dir,
            k_folds=run_cfg["k_folds"],
            seed=run_cfg["seed"],
            disable_log=run_cfg["disable_log"],
        )

        # Save to output directory
        save_config_run_dir(cfg=dict(flat_run_cfg), run_dir=run_dir)
        results_df.to_csv(run_dir / PART_METRICS_CSV, index=False)

        print("Five number summary across participants:")
        summary_df = (
            results_df.drop(columns=[ID])
            .apply(lambda x: x.dropna().quantile([0, 0.25, 0.5, 0.75, 1]))
            .T
        )
        print(summary_df.to_markdown())

        # Log summary statistics to wandb
        if not run_cfg["disable_log"]:
            wandb.log(flatten_summary(summary_df, prefix="metrics"))


if __name__ == "__main__":
    main()
