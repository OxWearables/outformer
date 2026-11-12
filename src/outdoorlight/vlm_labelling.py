"""
Uses BLIP2 to caption whether images were indoors or outdoors
"""

# imports
import argparse
import os
import re
from typing import List

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import Blip2ForConditionalGeneration, Blip2Processor

import outdoorlight.constants as C

DEFAULT_PROMPT = "Question: Was this image taken indoors or outdoors? Options: indoors, outdoors, Answer:"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Captions images as either indoors or outdoors."
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size for processing images"
    )
    parser.add_argument(
        "--num_workers", type=int, default=30, help="Number of workers for data loading"
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0", help="Device to run the model on"
    )
    parser.add_argument(
        "--dataset", type=str, default="c24", help="Data-set to label: 'c24' or 'elsa'"
    )
    parser.add_argument(
        "--prompt", type=str, default=DEFAULT_PROMPT, help="Prompt for VLM"
    )
    return parser.parse_args()


def main():
    """
    Load in the images and caption them as either indoors or outdoors.
    """
    args = parse_args()

    prompt = args.prompt

    print(prompt)

    # Load in the image paths
    if args.dataset == "c24":
        img_df = pd.read_pickle(C.C24_IMG_PKL)
    elif args.dataset == "elsa":
        img_df = pd.read_pickle(C.ELSA_IMG_PKL)
    else:
        print("Invalid dataset argument!")

    img_paths = img_df["path"].tolist()

    # Caption the images
    captions = caption_images_BLIP2(
        image_paths=img_paths,
        checkpoint_name="Salesforce/blip2-flan-t5-xl",
        caption_prompt=args.prompt,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        max_new_tokens=2,
    )

    # Think about window smoothing or HMM smoothing.

    # Save as a pickle under BLIP_ANNOT_PKL
    img_df["blip2_label"] = captions

    if prompt != DEFAULT_PROMPT:
        prompt_slug = re.sub(r"\W+", "_", prompt).strip("_")[:20]
        save_path = C.ANOT_DIR / f"{args.dataset}_{prompt_slug}.pkl"
        img_df.to_pickle(save_path)
        print(f"Saved captions to {save_path}")
    else:
        if args.dataset == "c24":
            img_df.to_pickle(C.C24_BLIP_ANNOT_PKL)
            print(f"Saved captions to {C.C24_BLIP_ANNOT_PKL}")
        elif args.dataset == "elsa":
            img_df.to_pickle(C.ELSA_BLIP_ANNOT_PKL)
            print(f"Saved captions to {C.ELSA_BLIP_ANNOT_PKL}")

    return img_df


# Functions
def caption_images_BLIP2(
    image_paths,
    checkpoint_name: str = "Salesforce/blip2-flan-t5-xl",
    caption_prompt: str = "Question: Was this image taken indoors or outdoors? Options: indoors, outdoors, Answer:",
    batch_size: int = 64,
    num_workers: int = 10,
    device: str | None = None,
    **gen_kwargs,
) -> List[str]:
    """
    Given an iterable of image_paths, returns a list of text-based captions produced by
    BLIP2: https://huggingface.co/docs/transformers/main/en/model_doc/blip-2#blip2
    """
    os.environ["TOKENIZERS_PARALLELISM"] = (
        "false"  # avoid clashes with the tokenizer in multiprocessing
    )
    torch_dtype = (
        torch.float16
    )  # currently using float16 - what are implications of this?

    # create dataloader of image filepaths, and iterate through
    dataset = BLIP2ImageDataset(image_paths, caption_prompt, checkpoint_name)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    processor = Blip2Processor.from_pretrained(
        checkpoint_name, cache_dir=C.HF_CACHE_DIR
    )
    model = Blip2ForConditionalGeneration.from_pretrained(
        checkpoint_name, torch_dtype=torch_dtype, cache_dir=C.HF_CACHE_DIR
    )

    # single-GPU inference
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    model.to(device)

    # to save captions (should I preallocate memory)
    captions = []

    for batch in tqdm(dataloader):
        pixel_values, input_ids = batch
        output_ids = model.generate(  # generate specifies torch.no_grad()
            pixel_values=pixel_values.to(device, torch_dtype),
            input_ids=input_ids.to(device),
            **gen_kwargs,
        )
        batch_captions = processor.batch_decode(output_ids, skip_special_tokens=True)
        batch_captions = [caption.strip() for caption in batch_captions]

        captions += batch_captions

    # clear GPU memory
    del model
    torch.cuda.empty_cache()

    return captions


class BLIP2ImageDataset(Dataset):
    def __init__(
        self,
        image_paths: list[str],
        caption_prompt: str,
        checkpoint_name: str = "Salesforce/blip2-flan-t5-xl",
    ):
        self.image_paths = image_paths
        self.caption_prompt = caption_prompt
        # define image processor
        self.feature_extractor = Blip2Processor.from_pretrained(
            checkpoint_name, cache_dir=C.HF_CACHE_DIR
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        features = self.feature_extractor(
            images=Image.open(self.image_paths[idx]),
            text=self.caption_prompt,
            return_tensors="pt",
        )
        return features.pixel_values[0], features.input_ids[0]  # unbatch


if __name__ == "__main__":
    main()
