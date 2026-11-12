"""
Reload the Self-Supervised Learning (SSL) model from a local or remote repository.
"""

import shutil
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import dataloader, dataset
from tqdm import tqdm

from outdoorlight.constants import CACHE_DIR, SSL_WINDOW_SECS


def main():
    """
    Load each SSL model, and put do a forward pass on some dummy data.
    """
    # 5 second model
    ssl5 = get_sslnet(window_sec=5, features_only=True, use_pretrained=True)

    # 2. Get input and output shapes of the layers
    from torchinfo import summary

    summary(ssl5, input_size=(8, 3, 5 * 30))

    # get some example data to test out the batch inference
    accel = np.random.random_sample((8, 3, 5 * 30))
    embeds = embed_accel_sslnet(
        accel=accel, window_sec=5, batch_size=4, num_workers=2, device="cuda:2"
    )
    print(embeds.shape)


def embed_accel_sslnet(
    accel: np.ndarray,
    window_sec: int = 30,
    batch_size: int = 64,
    num_workers: int = 4,
    device: str = None,
) -> np.ndarray:
    """
    Embeds accelerometer windows using the SSLNet model and returns embeddings on CPU.

    Args:
        accel (np.ndarray): Accelerometer input of shape (N, 3, window_len)
        window_sec (int): Window size (5, 10, or 30)
        batch_size (int): Batch size for DataLoader
        num_workers (int): Number of worker processes for loading data
        device (str): Optional device override (e.g., 'cuda', 'cpu')

    Returns:
        torch.Tensor: Embeddings of shape (N, 512), on CPU
    """
    # check that window_sec * 30 matches the last shape
    exp_shape = window_sec * 30
    act_shape = accel.shape[-1]
    if exp_shape != act_shape:
        raise ValueError(
            f"Expected windows of length {window_sec}x30={exp_shape}, and got shape {accel.shape[-1]}"
        )

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    model = get_sslnet(window_sec=window_sec, features_only=True, use_pretrained=True)
    model.to(device)
    model.eval()

    dataset = AccWindowDataset(accel)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if device == "cuda" else False,
    )

    all_embeddings = []

    with torch.no_grad():
        for batch in tqdm(loader):
            batch = batch.to(device)
            embeddings = model(batch)
            embeddings = embeddings.squeeze(-1)  # model output is shape (B, 512, 1)
            all_embeddings.append(embeddings.cpu())  # keep on CPU for final result

    return torch.cat(all_embeddings, dim=0).numpy()


class AccWindowDataset(torch.utils.data.Dataset):
    def __init__(self, accel: np.ndarray):
        super().__init__()
        if not isinstance(accel, np.ndarray):
            raise TypeError("accel must be a NumPy ndarray")
        if accel.ndim != 3 or accel.shape[1] != 3:
            raise ValueError("Expected shape (N, 3, window_len)")
        self.accel = torch.tensor(accel, dtype=torch.float32)

    def __len__(self):
        return self.accel.shape[0]

    def __getitem__(self, idx):
        return self.accel[idx]


def get_sslnet(
    tag: str = "v1.0.0",
    window_sec: int = 30,
    features_only: bool = False,
    num_labels: int = 4,
    use_pretrained: bool = True,
    state_dict: OrderedDict = None,
    local_repo_path: str = None,
    force_reload: bool = False,
    verbose: bool = True,
    cache_path: Path = None,
) -> nn.Module:
    """
    Load and return a Self-Supervised Learning (SSL) model from a local or remote repo.

    The url for the model loading file in the remote repo is: https://github.com/OxWearables/ssl-wearables/blob/main/hubconf.py

    When using pretrained weights, the final classifier module is not pretrained, but appended for convenience.
    You can see this in the load_weights function from the repo:
    https://github.com/OxWearables/ssl-wearables/blob/150550ea5d41800229c95e36f88f5bf0d2e7cf04/hubconf.py#L30C4-L34C6

    To

    Args:
        tag (str): Tag or version of the remote repository. Default: "v1.0.0".
        window_sec (int): Model window size in seconds. Must be 5, 10, or 30.
        features_only (bool): If True, returns the feature extractor part of the model.
        num_labels (int): Number of class labels for the model output.
        use_pretrained (bool): If True, loads pretrained weights from repo.
        state_dict (OrderedDict): Optional manual state_dict to load into model.
        local_repo_path (str): Optional path to a local repo with model code.
        force_reload (bool): If True, deletes existing model cache before loading.
        verbose (bool): If True, enables verbose output.
        cache_path (Path): Custom cache path. Default is ./torch_hub_cache.

    Returns:
        nn.Module: Instantiated PyTorch model.
    """

    if window_sec not in SSL_WINDOW_SECS:
        raise ValueError("window_sec must be one of [5, 10, 30]")

    if num_labels < 1:
        raise ValueError("num_labels must be >= 1")

    model_name = f"harnet{window_sec}"
    repo_name = "ssl-wearables"
    full_repo = f"OxWearables/{repo_name}:{tag}"

    cache_dir = Path(cache_path or CACHE_DIR)
    torch.hub.set_dir(str(cache_dir))

    if local_repo_path:
        repo_path = local_repo_path
        source = "local"
    else:
        # Selective cache clearing
        if force_reload:
            for subdir in cache_dir.glob(f"*{repo_name}*{tag}*"):
                if subdir.is_dir():
                    shutil.rmtree(subdir)
                    if verbose:
                        print(f"[INFO] Cleared model cache: {subdir}")

        # Try to locate cached repo
        cached = next(
            (d for d in cache_dir.glob("*") if repo_name in d.name and tag in d.name),
            None,
        )

        repo_path = cached if cached else full_repo
        source = "local" if isinstance(repo_path, Path) else "github"

        if verbose:
            print(f"[INFO] Loading model from {repo_path} (source: {source})")

    try:
        sslnet: nn.Module = torch.hub.load(
            str(repo_path),
            model_name,
            source=source,
            trust_repo=True,
            class_num=num_labels,
            pretrained=use_pretrained,
            verbose=verbose,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model '{model_name}' from {repo_path}"
        ) from e

    if state_dict is not None:
        if not isinstance(state_dict, OrderedDict):
            raise TypeError("state_dict must be an instance of OrderedDict")
        sslnet.load_state_dict(state_dict)
        if verbose:
            print("[INFO] Custom state_dict loaded into model.")

    if features_only:
        if verbose:
            print("[INFO] Loading feature extractor only.")
        sslnet = ResNetBackbone(sslnet)

    return sslnet


class ResNetBackbone(nn.Module):
    def __init__(self, full_model):
        super().__init__()
        self.feature_extractor = full_model.feature_extractor

    def forward(self, x):
        return self.feature_extractor(x)


if __name__ == "__main__":
    main()
