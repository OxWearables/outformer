import math
from pathlib import Path
from pprint import pp
from typing import Tuple

import lightning as L
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.tuner import Tuner
from torch.utils.data import DataLoader, Dataset

from outdoorlight.constants import *
from outdoorlight.prep_light_dataset import outdoor_label_encoder


# Training code
def train_val_outformer(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    pred_data: pd.DataFrame,
    model_params: dict,
    run_dir: Path,
    disable_log: bool = True,
):
    if len(train_data) == 0 or len(val_data) == 0:
        raise ValueError("No training or validation data provided!")

    # ======== unpack the model_params
    # dataloaders
    train_batch_size = model_params["train_batch_size"]
    val_batch_size = model_params["val_batch_size"]
    num_workers = model_params["num_workers"]
    pin_memory = model_params["pin_memory"]
    prefetch_factor = model_params["prefetch_factor"]

    # dtypes
    modality_dtype = getattr(torch, model_params["modality_dtype"])
    label_dtype = getattr(torch, model_params["label_dtype"])
    mask_dtype = getattr(torch, model_params["mask_dtype"])
    matmul_precision = model_params["matmul_precision"]

    torch.set_float32_matmul_precision(matmul_precision)  # high or medium

    # model related
    model_proj_dims = model_params["model_proj_dims"]
    model_dim = model_params["model_dim"]
    num_layers = model_params["num_layers"]
    num_heads = model_params["num_heads"]
    dim_feedforward = model_params["dim_feedforward"]
    dropout = model_params["dropout"]
    pos_encoding_type = model_params["pos_encoding_type"]
    lr = model_params["lr"]
    betas = tuple(model_params["betas"])
    weight_decay = model_params["weight_decay"]

    norm_mods = model_params["norm_mods"]
    mod_dropout = model_params["mod_dropout"]

    # training related
    save_model = model_params["save_model"]
    patience = model_params["patience"]
    fast_dev_run = model_params[
        "fast_dev_run"
    ]  # run a single batch of data to check if the model is working, however, this does no call callbacks, so can't check logging, etc.
    overfit_batches = model_params[
        "overfit_batches"
    ]  # this gives the option to try overfit models to just a batch of data to see if the model is working
    max_epochs = model_params["max_epochs"]  # max epochs to train for
    accelerator = model_params["accelerator"]  # type of accelerator, e.g. GPU, CPU
    devices = model_params["devices"]  # which devices to use
    log_every_n_steps = model_params["log_every_n_steps"]

    # prediction threshold
    pred_threshold = model_params["pred_threshold"]

    # ========================= prepare the train and val data-sets
    model_proj_dims = {k: v for k, v in model_proj_dims.items() if v != 0}
    modality_names = list(model_proj_dims.keys())

    mod_dict = lambda df: {
        mod_name: df[mod_name].to_numpy() for mod_name in modality_names
    }
    train_modalities = mod_dict(train_data)
    train_labels = train_data[OUT_LAB].to_numpy()
    val_modalities = mod_dict(val_data)
    val_labels = val_data[OUT_LAB].to_numpy()
    pred_modalities = mod_dict(pred_data)
    # infer the modality n_tokens and channel_dims from the first sample of each modality in train
    n_tokens = None
    modality_channel_dims = {}

    for mod_name, mod_arr in train_modalities.items():
        shape_0 = mod_arr[0].shape
        if n_tokens is None:
            n_tokens = shape_0[0]
        elif n_tokens != shape_0[0]:
            raise ValueError(
                f"{mod_name} has n_tokens={shape_0[0]} where other modalities have {n_tokens}."
            )

        # potentially check if any modality is just shape (n_tokens,) in which case we would like to add a dim of 1 to the channel dim
        if len(shape_0) < 2:
            modality_channel_dims[mod_name] = 1
        else:
            modality_channel_dims[mod_name] = shape_0[1]

    # normalise the modalities based on statistics from the train_modalities
    if norm_mods:
        train_means = {
            mod_name: np.mean(np.concat(mod))
            for mod_name, mod in train_modalities.items()
        }
        train_sds = {
            mod_name: np.std(np.concat(mod))
            for mod_name, mod in train_modalities.items()
        }
        print("Normalisation constants:\nMeans:")
        pp(train_means)
        print("S.D.:")
        pp(train_sds)
        norm = lambda modalities: {
            mod_name: (mod - train_means[mod_name]) / train_sds[mod_name]
            for mod_name, mod in modalities.items()
        }
        train_modalities = norm(train_modalities)
        val_modalities = norm(val_modalities)
        pred_modalities = norm(pred_modalities)

    undef_ints = outdoor_label_encoder().transform(UNDEFINED_LABELS)
    train_dataset = MultiModalDataset(
        modalities=train_modalities,
        labels=train_labels,
        undefined_label_values=undef_ints,
        modality_dtype=modality_dtype,
        label_dtype=label_dtype,
        mask_dtype=mask_dtype,
        mod_dropout=mod_dropout,
    )
    val_dataset = MultiModalDataset(
        modalities=val_modalities,
        labels=val_labels,
        undefined_label_values=undef_ints,
        modality_dtype=modality_dtype,
        label_dtype=label_dtype,
        mask_dtype=mask_dtype,
    )
    pred_dataset = MultiModalDataset(
        modalities=pred_modalities,
        labels=None,
        undefined_label_values=undef_ints,
        modality_dtype=modality_dtype,
        label_dtype=label_dtype,
        mask_dtype=mask_dtype,
    )

    # make dataloaders
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
    )
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        drop_last=False,
    )
    pred_loader = DataLoader(
        dataset=pred_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        drop_last=False,
    )

    # Sanity check - print shapes in batch
    for name, data_set in zip(["train", "val"], [train_dataset, val_dataset]):
        print(f"\nShapes for {name} batch of 2 samples")
        for batch in DataLoader(data_set, batch_size=2):
            break
        for key, val in batch.items():
            print(f" - {key}: {tuple(val.shape)}")

    # ============= Create the model
    mod_io_dims = {
        mod_name: (modality_channel_dims[mod_name], model_proj_dims[mod_name])
        for mod_name in modality_names
    }
    # model outputs n_tokens of length output_dim, and we want this to match the label length when flattened.
    output_dim = train_labels[0].shape[0] // n_tokens

    outformer = OutFormer(
        mod_io_dims=mod_io_dims,
        output_dim=output_dim,
        model_dim=model_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        max_len=n_tokens,
        pos_encoding_type=pos_encoding_type,
        lr=lr if lr is not None else 1e-3,
        betas=betas,
        weight_decay=weight_decay,
    )

    callbacks = []
    if save_model:
        callbacks.append(
            ModelCheckpoint(
                dirpath=run_dir, monitor=VAL_LOSS, save_top_k=1, mode="min"
            ),  # save the best model based on the validation loss
        )
    if patience >= 1:  # add early stopping
        callbacks.append(
            EarlyStopping(
                monitor=VAL_LOSS,
                patience=patience,  # how many validation losses with no improvement before stopping
                mode="min",
            ),  # ely stopping based on the validation loss
        )

    logger = False
    if not disable_log:
        logger = WandbLogger()  # might have to pass in a project name

    # ================== Train the model
    trainer = L.Trainer(
        fast_dev_run=fast_dev_run,  # run a single batch of data to check if the model is working, however, this does no call callbacks, so can't check logging, etc.
        overfit_batches=overfit_batches,  # this gives the option to try overfit models to just a batch of data to see if the model is working
        max_epochs=max_epochs,  # max epochs to train for
        deterministic=True,  # fix the random seed for reproducibility
        accelerator=accelerator,  # type of accelerator, e.g. GPU, CPU
        devices=devices,  # which devices to use
        callbacks=callbacks,  # list of callbacks
        logger=logger,  # logger
        log_every_n_steps=log_every_n_steps,
        default_root_dir=run_dir,
        enable_checkpointing=save_model,
    )

    if overfit_batches:
        val_loader = train_loader

    #  Tune the learning rate if not given
    if lr is None:
        tuner = Tuner(trainer)
        tuner.lr_find(
            outformer, train_dataloaders=train_loader, val_dataloaders=val_loader
        )

    print(f"Model learning rate: {outformer.lr:.1e}")

    trainer.fit(outformer, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # ============== Reload the best model and make predictions
    ckpt_paths = sorted(Path(run_dir).glob("*.ckpt"))
    if len(ckpt_paths) >= 1:
        ckpt_path = ckpt_paths[-1]
        outformer = OutFormer.load_from_checkpoint(ckpt_path)
    else:
        print("No checkpoints were saved.")

    # otherwise just use the current model
    sig_preds = trainer.predict(outformer, pred_loader)
    # concatenate all the batches
    sig_preds = torch.cat(sig_preds)
    sig_preds = sig_preds.numpy()
    bin_preds = (sig_preds > pred_threshold).astype(int)

    if fast_dev_run or overfit_batches:
        print(
            "You are in `fast_dev_run` or `overfit_batches` mode and have not made valid predictions so things will likely go wrong from here."
        )

    return bin_preds


def reload_predict_outformer(
    pred_data: pd.DataFrame,
    model_params: dict,
    model_ckpt,
):
    # ======== unpack the model_params
    # dataloaders
    val_batch_size = model_params["val_batch_size"]
    num_workers = model_params["num_workers"]
    pin_memory = model_params["pin_memory"]
    prefetch_factor = model_params["prefetch_factor"]

    # dtypes
    modality_dtype = getattr(torch, model_params["modality_dtype"])
    label_dtype = getattr(torch, model_params["label_dtype"])
    mask_dtype = getattr(torch, model_params["mask_dtype"])
    matmul_precision = model_params["matmul_precision"]

    torch.set_float32_matmul_precision(matmul_precision)  # high or medium

    # model related
    model_proj_dims = model_params["model_proj_dims"]
    norm_mods = model_params[
        "norm_mods"
    ]  # currently not implemented, if this is - we need to then save the training normalisation stats

    accelerator = model_params["accelerator"]  # type of accelerator, e.g. GPU, CPU
    devices = model_params["devices"]  # which devices to use

    # prediction threshold
    pred_threshold = model_params["pred_threshold"]

    # ========================= prepare the train and val data-sets
    model_proj_dims = {k: v for k, v in model_proj_dims.items() if v != 0}
    modality_names = list(model_proj_dims.keys())

    mod_dict = lambda df: {
        mod_name: df[mod_name].to_numpy() for mod_name in modality_names
    }
    pred_modalities = mod_dict(pred_data)

    # normalise the modalities based on statistics from the train_modalities
    if norm_mods:
        raise NotImplementedError

    pred_dataset = MultiModalDataset(
        modalities=pred_modalities,
        labels=None,
        undefined_label_values=None,
        modality_dtype=modality_dtype,
        label_dtype=label_dtype,
        mask_dtype=mask_dtype,
    )
    pred_loader = DataLoader(
        dataset=pred_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        drop_last=False,
    )

    # ================== Train the model
    trainer = L.Trainer(
        accelerator=accelerator,  # type of accelerator, e.g. GPU, CPU
        devices=devices,  # which devices to use
        logger=False,
    )

    outformer = OutFormer.load_from_checkpoint(model_ckpt)
    sig_preds = trainer.predict(outformer, pred_loader)
    # concatenate all the batches
    sig_preds = torch.cat(sig_preds)
    sig_preds = sig_preds.numpy()
    bin_preds = (sig_preds > pred_threshold).astype(int)

    return bin_preds


class MultiModalDataset(Dataset):
    """
    Expects:
    Keyword args like:
    "modality": list[np.ndarray], where each ndarray has shape (n_tokens, modality_dim)

    Additionally:
    - labels: list[np.ndarray or torch.Tensor], each of shape (n_tokens,)
    - undefined_label_values: list[int] or set[int], values to be masked out in training

    All modalities and labels must:
    - Have the same number of samples (same list length)
    - Use arrays of the same sequence length (n_tokens)
    """

    def __init__(
        self,
        modalities: dict,
        labels=None,
        undefined_label_values=None,
        modality_dtype=torch.float32,
        label_dtype=torch.float32,
        mask_dtype=torch.float32,
        mod_dropout: bool | float = False,
    ):
        super().__init__()
        self.modalities = {}
        self.modality_names = list(modalities.keys())
        self.has_labels = labels is not None

        # Convert modalities to tensors
        for mod_name, mod_list in modalities.items():
            if not all(isinstance(arr, (np.ndarray, torch.Tensor)) for arr in mod_list):
                raise TypeError(
                    f"All entries for modality '{mod_name}' must be np.ndarray or torch.Tensor."
                )
            self.modalities[mod_name] = []
            for arr in mod_list:
                mod_tensor = None
                if isinstance(arr, np.ndarray):
                    mod_tensor = torch.tensor(arr, dtype=modality_dtype)
                else:
                    mod_tensor = arr.to(modality_dtype)

                # if it is 1d, then add a channel dimension of 1
                if mod_tensor.ndim == 1:
                    mod_tensor = mod_tensor.unsqueeze(-1)

                self.modalities[mod_name].append(mod_tensor)

        # Ensure all modality lists have the same number of samples
        lengths = [len(v) for v in self.modalities.values()]
        if len(set(lengths)) != 1:
            raise ValueError("All modality lists must be the same length.")
        self.n_samples = lengths[0]

        # Check consistent sequence lengths
        n_tokens_set = {mod_data[0].shape[0] for mod_data in self.modalities.values()}
        if len(n_tokens_set) != 1:
            raise ValueError(
                "All modalities must have the same number of tokens per sample."
            )
        self.n_tokens = next(iter(n_tokens_set))

        # Set up RNG for randomly dropping out modalities
        self.mod_dropout = mod_dropout
        self.rng = np.random.default_rng()

        # Handle labels and masks
        if self.has_labels:
            if not all(isinstance(arr, (np.ndarray, torch.Tensor)) for arr in labels):
                raise TypeError("All label entries must be np.ndarray or torch.Tensor.")
            if len(labels) != self.n_samples:
                raise ValueError(
                    "Labels must have the same number of samples as the modalities."
                )
            if undefined_label_values is None:
                print("No undefined labels values were passed...")

            self.labels = [
                (
                    torch.tensor(arr, dtype=label_dtype)
                    if isinstance(arr, np.ndarray)
                    else arr.to(label_dtype)
                )
                for arr in labels
            ]

            # Compute masks
            self.undefined_label_values = torch.tensor(
                undefined_label_values, dtype=label_dtype
            )
            undef_masks = [
                torch.isin(label, self.undefined_label_values) for label in self.labels
            ]

            # Make the undefined labels = 0.0 so that we can still compute BCE loss
            for i, mask in enumerate(undef_masks):
                self.labels[i][mask] = 0.0

            # Create masks of valid labels
            self.masks = [(~mask).to(mask_dtype) for mask in undef_masks]

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        sample = {
            mod_name: mod_data[index] for mod_name, mod_data in self.modalities.items()
        }
        # Drop out some modalities if self.mod_dropout is not False
        if self.mod_dropout:
            mod_names = [
                mod_name
                for mod_name in list(sample.keys())
                if mod_name not in CART_TIMES
            ]
            self.rng.shuffle(mod_names)

            # drop out the other modalities with some probability
            for mod_name in mod_names[:-1]:
                if self.rng.random() <= self.mod_dropout:
                    sample[mod_name] = torch.zeros_like(sample[mod_name])

        if self.has_labels:
            sample[OUT_LAB] = self.labels[index]
            sample[MASK] = self.masks[index]
        return sample


# Model
class OutFormer(L.LightningModule):
    def __init__(
        self,
        mod_io_dims: dict,
        output_dim: int,
        model_dim: int = 512,
        pos_encoding_type: str = "sinusoidal",  # 'sinusoidal', 'learned', or None
        num_layers: int = 6,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_len: int = 500,
        # Optimiser
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 1e-2,
    ):
        super().__init__()
        # Save hyperparameters
        self.save_hyperparameters()

        # Modality names
        self.modality_names = mod_io_dims.keys()
        self.mod_io_dims = mod_io_dims

        # Model components
        self.multi_modal_emb = MultiModalInputEmbedder(
            mod_io_dims=mod_io_dims, model_dim=model_dim
        )
        self.output_proj = nn.Linear(model_dim, output_dim)

        if pos_encoding_type == "sinusoidal":
            self.pos_encoder = SinusoidalPositionalEncoding(model_dim, max_len)
        elif pos_encoding_type == "learned":
            self.pos_encoder = LearnedPositionalEncoding(max_len, model_dim)
        else:
            self.pos_encoder = nn.Identity()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,  # makes input shape (batch, seq, dim)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        # Loss function
        self.loss_fn = nn.BCEWithLogitsLoss(reduction="none")

        # Optimizer params
        self.lr = lr
        self.betas = betas
        self.weight_decay = weight_decay

    def __repr__(self):
        return str(self.mod_io_dims)

    def forward(self, batch):
        """
        The multi_modal_emb will pick out the relevant modalities from the batch
        """
        # modalities: Dict[ "mod_name": (batch_size, T, D) ]
        x = self.multi_modal_emb(batch)  # -> (batch_size, T, model_dim)
        x = self.pos_encoder(x)
        x = self.encoder(x)  # -> (batch_size, T, model_dim)
        x = self.output_proj(x)  # -> (batch_size, T, output_dim)
        return torch.flatten(x, start_dim=1)  # -> (batch_size, T*output_dim)

    def training_step(self, batch, batch_idx):
        y = self(batch)
        labels = batch[OUT_LAB]
        label_mask = batch[MASK]

        # compute the binary cross_entropy loss across of the unmasked entries
        loss = self.loss_fn(input=y, target=labels)

        # mask out the target entries which are == self.undef_int (unknown)
        masked_loss = loss * label_mask
        mean_loss = masked_loss.sum() / label_mask.sum().clamp(min=1.0)

        # log
        self.log(
            TRAIN_LOSS,
            mean_loss,
            prog_bar=True,  # display in progress bar
            sync_dist=False,  # whether to reduce the metric across devices
            on_step=True,  # whether to
            on_epoch=True,
        )

        return mean_loss

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            betas=self.betas,
            weight_decay=self.weight_decay,
        )

    def validation_step(self, batch, batch_idx):
        y = self(batch)
        labels = batch[OUT_LAB]
        label_mask = batch[MASK]

        loss = self.loss_fn(input=y, target=labels)

        # mask out the target entries which are == self.undef_int (unknown)
        masked_loss = loss * label_mask
        mean_loss = masked_loss.sum() / label_mask.sum().clamp(min=1.0)

        # log
        self.log(
            VAL_LOSS,
            mean_loss,
            prog_bar=True,
            sync_dist=True,  # whether to reduce the metric across devices
            on_step=False,  # whether log per step
            on_epoch=True,  # log per epoch
        )

        return mean_loss

    def predict_step(self, batch, batch_idx):
        # take all the modality info in the batch, pass it through and apply sigmoid
        modalities = {mod_name: batch[mod_name] for mod_name in self.modality_names}
        y = self(modalities)
        return F.sigmoid(y)


class MultiModalInputEmbedder(nn.Module):
    def __init__(self, mod_io_dims, model_dim):
        super().__init__()
        self.modality_proj = nn.ParameterDict()
        total_dim = 0
        for mod, (in_dim, out_dim) in mod_io_dims.items():
            self.modality_proj[mod] = nn.Linear(in_dim, out_dim)
            total_dim += out_dim

        self.unify = nn.Linear(total_dim, model_dim)

    def forward(self, modalities):
        """
        Takes in a dictionary of modality_name: modality_batch_data,
        embeds each, and concatenates them in a consistent order.
        """
        projected = []

        for mod_name in self.modality_proj.keys():
            if mod_name not in modalities:
                raise ValueError(f"Missing modality '{mod_name}' in input.")
            x = modalities[mod_name]
            x_proj = self.modality_proj[mod_name](x)
            projected.append(x_proj)

        x = torch.cat(projected, dim=-1)  # (batch, T, total_proj_dim)
        return self.unify(x)  # (batch, T, model_dim)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape (1, max_len, dim)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, max_len, dim):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, dim))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


def test():
    """
    Tests out the model on some data...
    """
    dev_path = PROCESSED_DIR / "2025-04-17/13-26-11/dev.pkl"
    df = pd.read_pickle(dev_path)

    lab_enc = outdoor_label_encoder()
    undef_ints = lab_enc.transform(UNDEFINED_LABELS)

    # Set up data
    mod_proj_dim = {
        LIGHT: 64,  # 30 -> 64
        TEMP: 64,  # 30 -> 64
        ACC_EMBEDS: 128,  # 1025 -> 128
    }
    modality_names = list(mod_proj_dim.keys())
    modalities = {mod_name: df[mod_name].to_numpy() for mod_name in modality_names}
    mod_dim = {mod_name: arr[0].shape[-1] for mod_name, arr in modalities.items()}

    labels = df[OUT_LAB].to_numpy()

    data_set = MultiModalDataset(
        modalities=modalities, labels=labels, undefined_label_values=undef_ints
    )
    data_loader = DataLoader(dataset=data_set, batch_size=8)

    for batch in data_loader:
        break

    batch_size, n_tokens, _ = batch[modality_names[0]].shape
    window_readings = batch[OUT_LAB].shape[1]

    for key, val in batch.items():
        print(key, val.shape)

    bool_mask = batch[MASK] == 1.0
    defined_labels = batch[OUT_LAB][bool_mask]
    print(defined_labels)

    # Set up model
    mod_io_dims = {
        mod_name: (mod_dim[mod_name], mod_proj_dim[mod_name])
        for mod_name in modality_names
    }

    outformer = OutFormer(
        mod_io_dims=mod_io_dims,
        output_dim=window_readings
        // n_tokens,  # window_readings = window_secs * label_hz,n_tokens = window_secs / token_secs,
        model_dim=256,
        num_layers=2,
        num_heads=2,
        dim_feedforward=256,
        dropout=0.1,
        max_len=n_tokens,
        pos_encoding_type="sinusoidal",
    )

    # test forward pass
    y = outformer(batch)
    print(y.shape)

    # test training step
    train_loss = outformer.training_step(batch, 0)
    print(train_loss)

    # test validation step
    val_loss = outformer.validation_step(batch, 0)
    print(val_loss)

    # test predict_step
    preds = outformer.predict_step(batch, 0)
    print(preds.shape)


if __name__ == "__main__":
    test()
