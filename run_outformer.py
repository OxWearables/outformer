"""Run Outformer on one or more AX3 .cwa files."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

from outdoorlight.constants import CFG_DIR
from outdoorlight.infer import infer_outdoors


def main():
    parser = argparse.ArgumentParser(description="Run Outformer on AX3 .cwa files")
    parser.add_argument("cwa_files", nargs="+", help="Path(s) to .cwa or .cwa.gz files")
    parser.add_argument("--output-dir", default="predictions", help="Directory to save predictions (default: predictions)")
    parser.add_argument("--ckpt", default=None, help="Path to checkpoint file (default: download from HuggingFace)")
    args = parser.parse_args()

    if args.ckpt:
        ckpt_path = args.ckpt
    else:
        print("Downloading checkpoint from HuggingFace...")
        ckpt_path = hf_hub_download(
            repo_id="eleanorwiesler/outformer",
            filename="outformer.ckpt",
            local_dir="ckpt",
        )
        print(f"Checkpoint: {ckpt_path}")

    data_cfg = OmegaConf.load(CFG_DIR / "data" / "c24_5min_5min.yaml")
    model_cfg = OmegaConf.load(CFG_DIR / "model" / "bestformer_small.yaml")

    for cwa_file in args.cwa_files:
        cwa_path = Path(cwa_file)
        if not cwa_path.exists():
            print(f"File not found: {cwa_file}, skipping...")
            continue

        print(f"\nProcessing: {cwa_path.name}")
        infer_outdoors(
            cwa_fp=str(cwa_path),
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            model_ckpt=ckpt_path,
            save_dir=args.output_dir,
        )

    print(f"\nDone. Results saved to '{args.output_dir}/'.")


if __name__ == "__main__":
    main()
