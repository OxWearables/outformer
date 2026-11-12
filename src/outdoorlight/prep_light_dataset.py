import json
from dataclasses import dataclass
from datetime import datetime
from json.decoder import JSONDecodeError
from multiprocessing import Pool
from pprint import pp
from typing import Dict, Set

import actipy
import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, ListConfig, OmegaConf
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from outdoorlight.constants import *
from outdoorlight.features import (
    extract_acc_features,
    get_acc_feature_names,
    time_to_cartesian,
)
from outdoorlight.sslnet import embed_accel_sslnet
from outdoorlight.utils import config_hash, spread_label_time


# Dataclasses
@dataclass
class ParticipantLabels:
    labels: np.ndarray
    start_times: np.ndarray
    end_times: np.ndarray | None


@dataclass
class LabelsData:
    part_labels: Dict[int, ParticipantLabels]
    dev_ids: Set[int] | None = None
    test_ids: Set[int] | None = None


@dataclass
class CWADevTest:
    dev_df: pd.DataFrame
    test_df: pd.DataFrame


@hydra.main(
    version_base=None, config_path=str(DATA_CFG_DIR), config_name="c24_default.yaml"
)
def main(cfg: DictConfig) -> bool:
    cfg = OmegaConf.to_container(cfg, resolve=True)
    pp(cfg)
    dfs = process_capture24_light(
        **cfg,
    )
    print(dfs.dev_df.head())


@dataclass
class CWAProcessingConfig:
    # actipy processing
    filepath: Path | None
    lowpass_hz: int | None
    calibrate_gravity: bool
    detect_nonwear: bool
    actipy_resample_hz: int | None
    drop_nan: bool
    # label merging
    participant_labels: ParticipantLabels | None
    drop_all_undefined: bool
    drop_any_undefined: bool
    max_end_secs: int | None
    max_left_secs: int | None
    max_right_secs: int | None
    # window creation
    window_secs: int | None
    window_stride_secs: int | None
    token_secs: int | None
    drop_underfill_windows: bool
    drop_overfill_windows: bool
    # data resampling
    resample_accel_hz: int | None
    resample_light_hz: int | None
    resample_temp_hz: int | None
    resample_label_hz: int | None
    # creating time, accelerometer and other features
    log1_light: bool = False
    min_max_scale_light: bool = False
    min_max_scale_temp: bool = False
    cartesian_time: bool = False
    acc_window_feats: bool = False


def process_capture24_light(
    save: bool = True,
    overwrite: bool = False,
    # dataset
    dataset: str = C24,
    # subset of participants
    subset_pids: ListConfig | list[int] | None = None,
    n_rand_participants: int | None = None,
    seed: int | None = None,
    # actipy processing
    lowpass_hz: int | None = None,
    calibrate_gravity: bool = True,
    detect_nonwear: bool = True,
    actipy_resample_hz: int = 30,
    drop_nan: bool = True,
    # label merging
    drop_all_undefined: bool = True,  # drops windows where every reading is undefined, but allows windows with some undefined labels
    drop_any_undefined: bool = False,  # drops any undefined reading
    max_end_secs: int = 120,  # for labels only defined by a start time, defines the maximum stop_time that we carry the label on for
    max_left_secs: int | None = None,
    max_right_secs: int | None = None,
    # window creation
    window_secs: int | None = 30,
    window_stride_secs: int | None = 30,
    token_secs: int | None = None,
    drop_underfill_windows: bool = True,
    drop_overfill_windows: bool = True,
    # data resampling
    resample_accel_hz: int | None = None,
    resample_light_per_minute: int | None = None,
    resample_temp_per_minute: int | None = None,
    resample_label_per_minute: int | None = None,
    # data transforms and features
    log1_light: bool = False,
    min_max_scale_light: bool = False,
    min_max_scale_temp: bool = False,
    cartesian_time: bool = False,
    acc_window_feats: bool = False,
    acc_ssl_embeds: bool = False,
    # number of workers
    num_workers: int = 10,
    device: str | None = None,
    batch_size: int = 8,
) -> CWADevTest:
    """
    Prepares the CAPTURE-24 or ELSA dataset for outdoor prediction, returning dev and test dataframes.

    Each argument maps one-to-one onto a key in configs/data/*.yaml. Every training entry point
    (train_val.py, cross_val.py, predict.py, the sweeps) calls this with cfg.data, so the data config
    decides which models can be trained on the output (see "Which config for which model" below).

    Pipeline:
        1. Load the outdoor labels and the dev/test split (get_outdoor_labels): BLIP-2 labels
           for dev participants, manual labels for test participants.
        2. Select the participant CWA files (data/c24_cwa/ or data/elsa_cwa/) that have labels,
           i.e. are in the dev or test set.
        3. For each file in parallel (process_cwa): read with actipy, attach labels, optionally
           window, resample and compute features. Files without light data are skipped.
        4. Optionally embed the accelerometer tokens with SSLNet (acc_ssl_embeds).
        5. Split by participant into dev/test and save to data/processed/YYYY-MM-DD/hh-mm-ss/.

    Caching:
        A hash of all arguments except EXCLUDE_KEYS (save, overwrite, num_workers, device,
        batch_size) is stored in config.json. If a matching hash exists under data/processed/, that
        data is reloaded instead of being reprocessed, unless overwrite=True. Adding, removing or
        renaming an argument of this function changes the hash of every config and so invalidates
        all cached datasets.

    Output:
        CWADevTest(dev_df, test_df). Every row has id, start_time, time, light, temperature, x, y, z
        and outdoor_label (integer-encoded, see outdoor_label_encoder). Row and column shapes depend
        on windowing:
        - window_secs=None: one row per actipy sample, all scalar columns.
        - window_secs set, token_secs=None: one row per window. A modality is a scalar if it is
          resampled to one reading per window, otherwise a 1D array of window_secs * hz readings.
        - window_secs and token_secs set: one row per window. Signals are arrays of shape
          (n_tokens, readings_per_token) with n_tokens = window_secs / token_secs. time and
          outdoor_label are 1D arrays at resample_label_per_minute, so they only line up one label
          per token when resample_label_per_minute = 60 / token_secs.
        Optional extra columns: log1_light, norm_log1_light, norm_temp, time_{day,year}_{sin,cos},
        the handcrafted accelerometer features (get_acc_feature_names) and accel_embeds.

    Args:
        save: write the processed data to data/processed/.
        overwrite: reprocess even if a cached dataset with the same hash exists.
        dataset: C24 ("CAPTURE24") or ELSA ("ELSA").
        subset_pids: only keep these participant ids.
        n_rand_participants: only keep this many randomly chosen participants (useful for quick tests).
        seed: seed for n_rand_participants.

        lowpass_hz: actipy low-pass filter cutoff, or None for no filtering.
        calibrate_gravity: actipy gravity calibration.
        detect_nonwear: actipy non-wear detection (sets non-wear periods to NaN).
        actipy_resample_hz: sampling rate that actipy resamples all signals to. This is the base
            rate for any modality without its own resample_* setting.
        drop_nan: drop rows with NaNs after reading (e.g. non-wear). Required by acc_ssl_embeds,
            and resampling with NaNs present will probably fail.

        drop_all_undefined: drop windows where every label is undefined, keeping windows that
            have some undefined labels. Also trims each recording to the span between its first
            and last defined label.
        drop_any_undefined: drop every row with an undefined/uncodeable label, before windowing.
            Also trims each recording like drop_all_undefined. Participants without labels are
            dropped entirely.
        max_end_secs: labels that only have a start time (e.g. one wearable camera image) are
            carried forward for at most this many seconds, or until the next label starts.
        max_left_secs, max_right_secs: alternative to max_end_secs. Each label is spread this many
            seconds either side of its timestamp, splitting the difference with differing
            neighbours (utils.spread_label_time). Only used when max_end_secs is None and both
            are set.

        window_secs: window length in seconds, or None to skip windowing.
        window_stride_secs: step between window starts, or None for non-overlapping windows. A
            stride smaller than window_secs gives overlapping windows, i.e. more training samples.
        token_secs: split each window into tokens of this length (needed by the Outformer).
            window_secs must be divisible by token_secs. With acc_ssl_embeds, token_secs must be
            one of SSL_WINDOW_SECS (5, 10, 30) and defaults to window_secs.
        drop_underfill_windows: drop windows with fewer than window_secs * actipy_resample_hz
            samples (e.g. gaps from non-wear).
        drop_overfill_windows: drop windows with more samples than expected; otherwise truncate them.

        resample_accel_hz: resample x, y, z within each window to this rate, or None to keep
            actipy_resample_hz.
        resample_light_per_minute, resample_temp_per_minute: resample light and temperature to
            this many readings per minute (linear interpolation; a single reading is the mean).
        resample_label_per_minute: resample time and outdoor_label to this many readings per
            minute (labels by mode, times by even spacing). This sets the resolution at which
            predictions are made and evaluated.

        log1_light: add log1_light = log(1 + lux).
        min_max_scale_light: add norm_log1_light, log(1 + lux) min-max scaled per participant.
        min_max_scale_temp: add norm_temp, temperature min-max scaled per participant.
            Both scalings use the participant's whole recording, after any trimming to the
            labelled span.
        cartesian_time: add time_{day,year}_{sin,cos}, computed from the time column.
        acc_window_feats: add handcrafted accelerometer features per window (or per token).
            Needs window_secs and an accelerometer rate of at least 11 Hz.
        acc_ssl_embeds: add accel_embeds, the OxWearables SSLNet embedding of each token (or
            window). Needs drop_nan=True, and runs much faster on a GPU (device).

        num_workers: processes used to read CWA files in parallel; also passed to the SSLNet dataloader.
        device: torch device for SSLNet, e.g. "cuda:0" or "cpu".
        batch_size: SSLNet batch size.

    Which config for which model:
        - logistic / rf / light_cutoff / kmeans (configs/data/c24_light.yaml): need one scalar per
          row for every feature in the model's `feats`. Use 30 s windows, no tokens, and
          resample_*_per_minute = 2, so each window becomes a single reading. Turn on whichever
          features are listed in `feats` (log1_light, min_max_scale_*, cartesian_time,
          acc_window_feats).
        - majority_class: anything with outdoor_label.
        - outformer and bestformer_* (configs/data/c24_5min_*.yaml): need window_secs and
          token_secs set, and resample_label_per_minute = 60 / token_secs, so every modality
          and the labels have n_tokens as their first dimension. Every key in the model's
          model_proj_dims must exist as a column, e.g. bestformer_small needs cartesian_time,
          min_max_scale_light, min_max_scale_temp and acc_ssl_embeds (x, y, z are always present).
    """
    # Get the function arguments and create a hash for the current configuration to figure out if this has been run before
    data_cfg = dict(locals())
    cfg_hash = config_hash(
        data_cfg,
        exclude_keys=EXCLUDE_KEYS,
    )
    save_path = find_existing_dataset_path(PROCESSED_DIR, cfg_hash)

    if save_path:
        if (
            overwrite
        ):  # notify that we might just be reprocessing the data in the same way
            print("Current config has been run before: ", save_path)
        else:  # just reload
            dfs = reload_light_data(save_path)
            if dfs.dev_df is not None:
                return dfs

    # Warn if save is not true
    if not save:
        print("Warning: Save is set to False, so the data will not be saved.")

    # Warn if acc_window_feats is true, but window_secs is None
    if acc_window_feats and window_secs is None:
        raise ValueError(
            "acc_window_feats is True, but window_secs is None. Accelerometer features are computed over local windows and require window_secs to be set."
        )

    # Warn if acc_window_feats is true, but the sampling frequency is too low
    acc_freq = (
        resample_accel_hz if resample_accel_hz is not None else actipy_resample_hz
    )
    if acc_window_feats and acc_freq < 11:
        raise ValueError(
            "acc_window_feats is True, but the sampling frequency is too low. Certain features cannot be calculated."
        )

    # Warn if acc_ssl_embeds and window_secs is not divisible by token_secs
    if acc_ssl_embeds:
        if token_secs is None:
            token_secs = window_secs
        if token_secs not in SSL_WINDOW_SECS:
            raise ValueError(
                f"acc_ssl_embeds is True, but the token size, {token_secs} seconds, is not the expected shape for the model, (5, 10 or 30 seconds)."
            )
        if window_secs % token_secs != 0:
            raise ValueError(
                f"acc_ssl_embeds is True, but window_secs={window_secs} is not divisible by token_secs={token_secs}."
            )

    # Warn if acc_ssl_embeds and we are not dropping NaN readings
    if acc_ssl_embeds and not drop_nan:
        raise ValueError(
            "acc_ssl_embeds is True, but drop_nan is False - we currently don't have an imputation strategy for NaNs and the SSLNet model cannot handle them."
        )

    # Get the labels, start_times and end_times for each participant
    labels_data = get_outdoor_labels(dataset=dataset)
    part_labels = labels_data.part_labels

    if dataset == C24:
        cwa_fps = list(C24_CWA_DIR.glob("[0-9][0-9][0-9].*"))
        ids = [get_c24_id(fp) for fp in cwa_fps]
    elif dataset == ELSA:
        cwa_fps = list(ELSA_CWA_DIR.glob("*.CWA.gz"))
        ids = [get_elsa_id(fp) for fp in cwa_fps]
    else:
        raise ValueError(f"dataset: {dataset} not recognised.")

    # sort ids
    cwa_fps, ids = zip(*sorted(zip(cwa_fps, ids), key=lambda x: x[1]))

    # exclude cwas without labels (e.g. no camera data), as they would not end up in the dev or test set
    labelled_ids = labels_data.dev_ids | labels_data.test_ids
    unlabelled_ids = [pid for pid in ids if pid not in labelled_ids]
    if unlabelled_ids:
        print(f"Skipping {len(unlabelled_ids)} participants without labels.")
    cwa_fps, ids = zip(
        *[(fp, pid) for fp, pid in zip(cwa_fps, ids) if pid in labelled_ids]
    )

    # Optionally take a subset of participants
    subset_pids = list(subset_pids) if subset_pids is not None else None
    if n_rand_participants is not None:
        rng = np.random.default_rng(seed)
        subset_pids = rng.choice(ids, n_rand_participants, replace=False)

    if subset_pids is not None:
        cwa_fps, ids = zip(
            *[(fp, pid) for fp, pid in zip(cwa_fps, ids) if pid in subset_pids]
        )

    no_labels = ParticipantLabels(
        labels=np.array([]),
        start_times=np.array([]),
        end_times=np.array([]),
    )

    # convert resample to hz
    resample_light_hz = (
        None if resample_light_per_minute is None else resample_light_per_minute / 60.0
    )
    resample_temp_hz = (
        None if resample_temp_per_minute is None else resample_temp_per_minute / 60.0
    )
    resample_label_hz = (
        None if resample_label_per_minute is None else resample_label_per_minute / 60.0
    )

    tasks = [
        CWAProcessingConfig(
            filepath=fp,
            lowpass_hz=lowpass_hz,
            calibrate_gravity=calibrate_gravity,
            detect_nonwear=detect_nonwear,
            actipy_resample_hz=actipy_resample_hz,
            drop_nan=drop_nan,
            participant_labels=part_labels.get(idx, no_labels),
            drop_all_undefined=drop_all_undefined,
            drop_any_undefined=drop_any_undefined,
            max_end_secs=max_end_secs,
            max_left_secs=max_left_secs,
            max_right_secs=max_right_secs,
            window_secs=window_secs,
            window_stride_secs=window_stride_secs,
            token_secs=token_secs,
            drop_underfill_windows=drop_underfill_windows,
            drop_overfill_windows=drop_overfill_windows,
            resample_accel_hz=resample_accel_hz,
            resample_light_hz=resample_light_hz,
            resample_temp_hz=resample_temp_hz,
            resample_label_hz=resample_label_hz,
            log1_light=log1_light,
            min_max_scale_light=min_max_scale_light,
            min_max_scale_temp=min_max_scale_temp,
            cartesian_time=cartesian_time,
            acc_window_feats=acc_window_feats,
        )
        for fp, idx in zip(cwa_fps, ids)
    ]

    # Process in parallel
    print("Reading in CWA files...")
    if num_workers > 1:
        with Pool(processes=num_workers) as p:
            dfs = list(tqdm(p.imap(process_cwa, tasks), total=len(tasks)))
    # ran into out of memory error when using 60 workers, which were all writing temporary files to /tmp
    else:
        dfs = [process_cwa(task) for task in tqdm(tasks)]

    # Remove any empty dataframes
    dfs = [df for df in dfs if len(df) > 0]

    df = pd.concat(dfs)

    # Optionally embed the accelerometer windows using the SSLNet model
    if acc_ssl_embeds:
        print("Embedding accelerometer data...")

        # shape: (n_windows, tokens_per_window, 3, readings_per_token)
        accel = np.stack(
            [
                np.stack(
                    df[col].to_numpy()
                )  # shape: (n_windows, tokens_per_window, readings_per_token) or (n_windows, readings_per_token)
                for col in [ACC_X, ACC_Y, ACC_Z]
            ],
            axis=-2,
        )

        accel_shape = accel.shape

        # Process embeddings
        if len(accel_shape) == 4:
            accel = accel.reshape(
                accel_shape[0] * accel_shape[1], accel_shape[2], accel_shape[3]
            )  # reshape to (n_windows * tokens_per_window, 3, readings_per_token)

        accel_embeds = embed_accel_sslnet(
            accel=accel,
            window_sec=token_secs,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
        )  # should be (n_windows * tokens_per_window, embed_dim)

        if len(accel_shape) == 4:
            accel_embeds = accel_embeds.reshape(accel_shape[0], accel_shape[1], -1)

        df[ACC_EMBEDS] = list(accel_embeds)

    # Split into dev and test sets and save
    dev_data = df[df[ID].isin(labels_data.dev_ids)]
    test_data = df[df[ID].isin(labels_data.test_ids)]
    # sort by id and time
    dev_data = dev_data.sort_values([ID, START_TIME])
    test_data = test_data.sort_values([ID, START_TIME])

    if save:
        try:
            save_path = save_light_data(
                PROCESSED_DIR, config=data_cfg, dev_df=dev_data, test_df=test_data
            )
        except Exception as e:
            print(f"Error saving data: {e}")

    print("Done!")
    return CWADevTest(dev_df=dev_data, test_df=test_data)


def find_existing_dataset_path(base_path: Path, cfg_hash: str) -> Path | None:
    """
    Search through subdirectories of the form YYYY-MM-DD/hh-mm-ss for a matching config hash.
    """
    for date_dir in sorted(base_path.iterdir()):
        if not date_dir.is_dir():
            continue
        for time_dir in sorted(date_dir.iterdir()):
            if not time_dir.is_dir():
                continue
            cfg_file = time_dir / CFG_JSON
            if cfg_file.exists():
                with open(cfg_file) as f:
                    try:
                        cfg = json.load(f)
                    except JSONDecodeError as e:
                        print(f"Invalid JSON in config file {cfg_file}: {e}")
                        continue
                if cfg.get(CFG_HASH) == cfg_hash:
                    return time_dir
    return None


def save_light_data(
    base_save_path: Path, config: dict, dev_df: pd.DataFrame, test_df: pd.DataFrame
) -> Path:
    """
    Saves the dev and test dataframes in a timestamped subfolder under base_save_path.
    Also saves the config used to process the data.
    Returns the full save path.
    """
    # Get config hash
    cfg_hash = config_hash(config, exclude_keys=EXCLUDE_KEYS)

    # Create timestamped subfolder
    timestamp = datetime.now().strftime("%Y-%m-%d/%H-%M-%S")
    save_path = base_save_path / timestamp
    save_path.mkdir(parents=True, exist_ok=True)

    # Save config with hash included
    args_to_save = dict(config)  # make a copy
    args_to_save[CFG_HASH] = cfg_hash
    with open(save_path / CFG_JSON, "w") as f:
        json.dump(args_to_save, f, indent=4)

    # Save data
    dev_df.to_pickle(save_path / C24_DEV_PKL)
    print(f"Saved dev data to {save_path / C24_DEV_PKL}")
    test_df.to_pickle(save_path / C24_TEST_PKL)
    print(f"Saved test data to {save_path / C24_TEST_PKL}")

    return save_path


def reload_light_data(save_path: Path) -> CWADevTest:
    """
    Reload the dev and test dataframes from the save path.
    """
    # check that a dev and test dataframe exists
    if (
        not (save_path / C24_DEV_PKL).exists()
        or not (save_path / C24_TEST_PKL).exists()
    ):
        return CWADevTest(dev_df=None, test_df=None)
    dev_df = pd.read_pickle(save_path / C24_DEV_PKL)
    test_df = pd.read_pickle(save_path / C24_TEST_PKL)
    return CWADevTest(dev_df=dev_df, test_df=test_df)


def process_cwa(cfg: CWAProcessingConfig) -> pd.DataFrame:
    """
    Processes a single CWA file and applies relevant labels.

    1. Read in the data with actipy, optionally downsampling and calibrating.
    2. Match up the labels with the data.
    3. Optionally drop rows with undefined labels.
    4. Create strided windows of the data, and downsample each modality appropriately.
    5. Check for mishaped windows and drop them if required.

    Currently, we use linear interpolation to resample the accelerometer, light and temperature data.
    We use mode downsampling to resample the labels.

    Args:
        cfg: CWAProcessingConfig containing file path, participant labels, and config.

    Returns:
        A pandas DataFrame with labeled accelerometer, light and temperature data.
    """
    # Actipy processing
    filepath = cfg.filepath
    lowpass_hz = cfg.lowpass_hz
    calibrate_gravity = cfg.calibrate_gravity
    detect_nonwear = cfg.detect_nonwear
    actipy_resample_hz = cfg.actipy_resample_hz
    drop_nan = cfg.drop_nan
    # Label merging
    participant_labels = cfg.participant_labels
    drop_all_undefined = cfg.drop_all_undefined
    drop_any_undefined = cfg.drop_any_undefined
    max_end_secs = cfg.max_end_secs
    max_left_secs = cfg.max_left_secs
    max_right_secs = cfg.max_right_secs
    # Window creation
    window_secs = cfg.window_secs
    window_stride_secs = cfg.window_stride_secs
    token_secs = cfg.token_secs
    drop_underfill_windows = cfg.drop_underfill_windows
    drop_overfill_windows = cfg.drop_overfill_windows
    # Data resampling
    resample_accel_hz = cfg.resample_accel_hz
    resample_light_hz = cfg.resample_light_hz
    resample_temp_hz = cfg.resample_temp_hz
    resample_label_hz = cfg.resample_label_hz
    # Creating time, accelerometer and other features
    log1_light = cfg.log1_light
    min_max_scale_light = cfg.min_max_scale_light
    min_max_scale_temp = cfg.min_max_scale_temp
    cartesian_time = cfg.cartesian_time
    acc_window_feats = cfg.acc_window_feats

    # Warnings resampling over nans is probably going to fail
    resampling = (
        resample_accel_hz or resample_light_hz or resample_temp_hz or resample_label_hz
    )
    if resampling and not drop_nan:
        print("Warning: Resampling with NaN values. This probably will fail.")

    # ========== 1. Read in the data with actipy, optionally downsampling and calibrating.
    data, _ = actipy.read_device(
        str(filepath),
        lowpass_hz=lowpass_hz,
        calibrate_gravity=calibrate_gravity,
        detect_nonwear=detect_nonwear,
        resample_hz=actipy_resample_hz,
        verbose=False,
    )  # takes ~ 30 seconds

    # Skip devices that did not record light, as every model relies on it
    if LIGHT not in data.columns or data[LIGHT].isna().all():
        print(f"No light data in {filepath.name}, so return an empty dataframe")
        return pd.DataFrame()

    # Make time a column
    data = data.reset_index()  # pop the time index into a column

    # Optional drop nan values
    if drop_nan:
        data = data.dropna()

    # ============ 2. Match up the labels with the data. and 3. Optionally drop rows with undefined labels.
    if "participant" in filepath.stem:
        part_id = get_elsa_id(filepath)
    else:
        part_id = get_c24_id(filepath)

    outdoor_enc = outdoor_label_encoder()
    undef_ints = outdoor_enc.transform(
        UNDEFINED_LABELS
    )  # integer labels of undefined labels
    # If there are no participant labels and drop_any_undefined is True, return an empty dataframe
    if len(participant_labels.labels) == 0:
        if drop_any_undefined:
            print(
                f"No labels for participant {part_id} and drop_any_undefined is True, so return an empty dataframe"
            )
            return pd.DataFrame()
        else:
            print(
                f"No labels for participant {part_id}, so assign all rows to undefined"
            )
            data[OUT_LAB] = outdoor_enc.transform([UNDEFINED])[0]
    else:  # There are labels, so match labels with data

        # drop all rows before the first non-trivial label time stamp, and after the last label time-stamp
        if drop_any_undefined or drop_all_undefined:
            # find the time-stamp of the first non-trivial label
            label_start = None
            labels = participant_labels.labels
            for i, label in enumerate(labels):
                if label not in undef_ints:
                    label_start = participant_labels.start_times[i]
                    break

            # find the timestamp of the last non-trivial label
            for i in range(len(labels) - 1, -1, -1):
                if labels[i] not in undef_ints:
                    break

            # if end_times are not defined
            if participant_labels.end_times is not None:
                label_end = participant_labels.end_times[i]
            else:
                label_end = participant_labels.start_times[i]

            # Only filter if valid label ranges found
            if label_start is not None and label_end is not None:
                data = data[
                    (data[TIME] >= label_start) & (data[TIME] <= label_end)
                ].copy()

        data[OUT_LAB] = apply_labels(
            labels=participant_labels.labels,
            l_start_times=participant_labels.start_times,
            l_end_times=participant_labels.end_times,
            times=data.time.values,
            missing_label=outdoor_enc.transform([UNDEFINED])[0],
            max_end_secs=max_end_secs,
            max_left_secs=max_left_secs,
            max_right_secs=max_right_secs,
        )

        if drop_any_undefined:
            # drop rows with either uncodeable or undefined labels
            data = data[~data[OUT_LAB].isin(undef_ints)]

    # Working out statistics to scale the data
    min_light = None
    max_light = None
    light_scale = None
    if min_max_scale_light:
        # Although we would ideally do this on a per day basis,
        # most participants in the data-set have only 1 day of data
        # so the global min/max is effectively the daily min/max
        log_lux = np.log1p(data[LIGHT])
        min_light = np.min(log_lux)
        max_light = np.max(log_lux)
        light_scale = np.max(
            [max_light - min_light, 1]
        )  # avoid division by zero errors

    min_temp = None
    max_temp = None
    temp_scale = None
    if min_max_scale_temp:
        # Scale temperature directly without applying log1
        temp = data[TEMP]
        min_temp = np.min(temp)
        max_temp = np.max(temp)
        temp_scale = np.max([max_temp - min_temp, 1])  # avoid division by zero errors

    #  =================== 3.a. No windowing, just return the data
    if window_secs is None:
        data[ID] = part_id  # add id
        data[START_TIME] = data[TIME]  # start times are just time

        # Optionally log1 light
        if log1_light:
            data[LOG1LIGHT] = np.log1p(data[LIGHT])

        # Optionally normalise light
        if min_max_scale_light:
            log_lux = np.log1p(data[LIGHT])
            data[NORMLOG1LIGHT] = (log_lux - min_light) / light_scale

        # Optionally normalise temperature
        if min_max_scale_temp:
            data[NORMTEMP] = (temp - min_temp) / temp_scale

        # Optionally convert time to cartesian coordinates
        if cartesian_time:
            time_feats = time_to_cartesian(data[TIME].to_numpy())
            # add the time columns to the data
            for k, v in time_feats.items():
                data[k] = v
        return data

    # 3.b.===============  Create strided windows of the data, and downsample each modality appropriately.
    if window_stride_secs is None:
        window_stride_secs = window_secs

    times = data[TIME].to_numpy()
    n_rows = len(times)
    start_idx = 0
    stride_ns = np.timedelta64(window_stride_secs, "s").astype("timedelta64[ns]")
    window_ns = np.timedelta64(window_secs, "s").astype("timedelta64[ns]")

    # Figure out desired shapes:
    default_hz = actipy_resample_hz
    if default_hz is None:
        # Infer the sample frequency from the time array
        default_hz = infer_sample_freq(times)
    expected_length = window_secs * default_hz

    mod_names = [
        ID,
        START_TIME,
        TIME,
        LIGHT,
        TEMP,
        ACC_X,
        ACC_Y,
        ACC_Z,
        OUT_LAB,
    ]
    windows = {name: [] for name in mod_names}

    # Modalities which could get resampled or reshaped
    reshape_params = [
        (TIME, resample_label_hz, None),
        (OUT_LAB, resample_label_hz, None),
        (LIGHT, resample_light_hz, token_secs),
        (TEMP, resample_temp_hz, token_secs),
        (ACC_X, resample_accel_hz, token_secs),
        (ACC_Y, resample_accel_hz, token_secs),
        (ACC_Z, resample_accel_hz, token_secs),
    ]

    mod_shapes = []
    for name, resample_hz, t_secs in reshape_params:
        hz = resample_hz if resample_hz else default_hz
        target_len = int(window_secs * hz)
        if t_secs:
            n_tokens = window_secs // t_secs
            token_len = target_len // n_tokens
            assert target_len == n_tokens * token_len
            mod_shapes.append((name, target_len, n_tokens, token_len))
            continue
        mod_shapes.append((name, target_len, None, None))

    while start_idx < n_rows:
        # ======================= Finding a valid window of data
        window_start = times[start_idx]
        window_end = window_start + window_ns

        # work out the end row such that times[end_idx] - times[start_idx] = window_ns
        end_idx = start_idx + 1
        while end_idx < n_rows and times[end_idx] < window_end:
            end_idx += 1

        # Create a window of data
        window_data = data.iloc[start_idx:end_idx]

        # Check if the window is underfilled
        actual_length = len(window_data)
        if drop_underfill_windows and actual_length < expected_length:
            # Move to the next window
            next_window_start = window_start + stride_ns
            while start_idx < n_rows and times[start_idx] < next_window_start:
                start_idx += 1
            continue

        # Check if window is overfilled
        if actual_length > expected_length:
            if drop_overfill_windows:
                # Move to the next window
                next_window_start = window_start + stride_ns
                while start_idx < n_rows and times[start_idx] < next_window_start:
                    start_idx += 1
                continue
            else:
                window_data = window_data.iloc[:expected_length]

        # Check if all of the labels are undefined
        if drop_all_undefined and window_data[OUT_LAB].isin(undef_ints).all():
            # Move to the next window
            next_window_start = window_start + stride_ns
            while start_idx < n_rows and times[start_idx] < next_window_start:
                start_idx += 1
            continue

        # =================== Adding window data
        # Add ID - one per window
        windows[ID].append(part_id)
        # Add start time - one per window
        windows[START_TIME].append(window_start)

        # ================ resample and reshape
        for name, target_len, n_tokens, token_len in mod_shapes:
            mod_data = window_data[name].to_numpy()
            if len(mod_data) != target_len:  # resample if not the target length
                if name == TIME:
                    mod_data = time_resample(mod_data, target_len=target_len)
                elif name == OUT_LAB:
                    mod_data = mode_downsample(mod_data, target_len=target_len)
                else:
                    mod_data = linear_resample(mod_data, target_len=target_len)
            if n_tokens and n_tokens > 1:  # reshape if needed
                mod_data = mod_data.reshape(n_tokens, token_len)

            # add the data to its entry's list
            windows[name].append(mod_data)

        # Move to the next window
        next_window_start = window_start + stride_ns
        while start_idx < n_rows and times[start_idx] < next_window_start:
            start_idx += 1

    # Create a DataFrame from the windows
    windows_df = pd.DataFrame(windows)

    if len(windows_df) == 0:
        return pd.DataFrame()

    # Optionally features
    # log 1 light
    if log1_light:
        windows_df[LOG1LIGHT] = windows_df[LIGHT].apply(lambda lux: np.log1p(lux))

    # norm light
    if min_max_scale_light:
        windows_df[NORMLOG1LIGHT] = windows_df[LIGHT].apply(
            lambda lux: (np.log1p(lux) - min_light) / light_scale
        )

    # norm temperature
    if min_max_scale_temp:
        windows_df[NORMTEMP] = windows_df[TEMP].apply(
            lambda temp: (temp - min_temp) / temp_scale
        )

    if acc_window_feats:
        # Extract features from the accelerometer data
        acc_hz = resample_accel_hz if resample_accel_hz else default_hz

        accel_data = np.stack(
            [
                np.stack(windows_df[ACC_X].to_numpy()),
                np.stack(windows_df[ACC_Y].to_numpy()),
                np.stack(windows_df[ACC_Z].to_numpy()),
            ],
            axis=-1,
        )

        # if window_secs + token_secs, then this will be (n_windows, n_tokens, token_secs*acc_hz, 3)
        # otherwise, just (n_windows, token_secs*acc_hz, 3)

        accel_shape = accel_data.shape
        if len(accel_shape) == 4:  # (n_windows, n_tokens, token_secs*acc_hz, 3)
            accel_data = accel_data.reshape(
                accel_shape[0] * accel_shape[1], accel_shape[2], accel_shape[3]
            )  # -> (n_windows*n_tokens, token_secs*acc_hz, 3)

        # Apply the function row-wise and collect dictionaries
        get_feats = lambda token: np.array(
            list(extract_acc_features(token, sample_rate=acc_hz).values())
        )

        acc_feats = np.stack([get_feats(acc) for acc in accel_data])  # -> (_, n_feats)

        if len(accel_shape) == 4:  #
            acc_feats = acc_feats.reshape(
                accel_shape[0], accel_shape[1], -1
            )  # -> (n_windows, n_tokens, n_feats)

        # bring n_feats to the front
        acc_feats = np.moveaxis(acc_feats, -1, 0)

        feat_names = get_acc_feature_names()

        acc_feat_df = pd.DataFrame(
            {name: list(acc_feats[i]) for i, name in enumerate(feat_names)}
        )

        # Concatenate the new features back into the original dataframe
        windows_df = pd.concat([windows_df, acc_feat_df], axis=1)

    # cartesian time
    if cartesian_time:
        time_feats_df = windows_df[TIME].apply(time_to_cartesian)
        time_feats_df = pd.DataFrame.from_records(time_feats_df)

        # Merge back into the original dataframe
        windows_df = pd.concat([windows_df, time_feats_df], axis=1)

    return windows_df


def infer_sample_freq(times: np.ndarray) -> int:
    """
    Infer the sample frequency from the time array.
    """
    if len(times) < 2:
        raise ValueError("Time array must have at least 2 elements")
    # sort times
    times = np.sort(times)
    dt = np.diff(times)
    med_dt = np.median(dt)  # median time between samples
    sample_freq = np.timedelta64(1, "s") / med_dt
    return sample_freq


def linear_resample(x: np.ndarray, target_len: int) -> np.ndarray | float:
    """
    Resample using linear interpolation.
    """
    original_len = len(x)
    original_indices = np.linspace(0, original_len - 1, original_len)
    if target_len == 1:
        return x.mean()
    target_indices = np.linspace(0, original_len - 1, target_len)
    return np.interp(target_indices, original_indices, x)


def time_resample(times: np.ndarray, target_len: int) -> np.ndarray:
    """
    Resample an array of N evenly sampled timepoints to target_len evenly sampled timepoints.
    Uses median delta to infer spacing. Extends range by one delta to generate evenly spaced output.
    """
    if len(times) < 2 or target_len <= 0:
        return np.array([], dtype=times.dtype)

    if target_len == 1:  # return the first time
        return times[0]

    # Infer robust delta and convert datetime64 to int64 for interpolation
    delta = np.median(times[1:] - times[:-1])
    times_int = times.astype("datetime64[ns]").astype("int64")
    delta_int = delta.astype("timedelta64[ns]").astype("int64")

    # Compute one-past-end in int64 space
    one_past_end_int = times_int[-1] + delta_int

    # Interpolate in int64 space, then convert back
    new_times_int = np.linspace(times_int[0], one_past_end_int, target_len + 1)[:-1]
    return new_times_int.astype("datetime64[ns]")


def mode_downsample(x: np.ndarray, target_len: int) -> np.ndarray | int:
    """
    Downsample categorical array `x` to `target_len` using mode over chunks.
    """
    if target_len <= 0:
        raise ValueError("target_len must be positive")

    if target_len == 1:
        values, counts = np.unique(x, return_counts=True)
        mode_value = values[np.argmax(counts)]
        return mode_value

    N = len(x)
    stride = N // target_len
    if stride == 0:
        raise ValueError("target_len is larger than the length of x")

    resampled = []

    for i in range(target_len):
        start = i * stride
        end = (i + 1) * stride if i < target_len - 1 else N
        window = x[start:end]

        # Count occurrences including -1
        values, counts = np.unique(window, return_counts=True)
        mode_value = values[np.argmax(counts)]
        resampled.append(mode_value)

    return np.array(resampled)


def apply_labels(
    labels: np.ndarray,
    l_start_times: np.ndarray,
    times: np.ndarray,
    l_end_times: np.ndarray | None = None,
    max_end_secs: np.timedelta64 | None = None,
    max_left_secs: int | None = None,
    max_right_secs: int | None = None,
    missing_label: int = -1,
) -> np.array:
    """
    For a list of labels with corresponding l_start_times and l_end_times,
    creates an array of len(times) where all times within the labelled intervals are assigned that label.

    Args:
        labels: labels of the labelled intervals
        l_start_times: np.datetime64 start times of the labelled intervals
        l_end_times: np.datetime64 end times of the labelled intervals, or None if max_end_secs is provided
        times: times of the data points
        max_end_secs: maximum duration of the label, if l_end_times is None
        missing_label: label to assign to times that are not within any labelled interval
    """
    # Initialize output labels with the missing_label value
    assigned_labels = np.full_like(times, missing_label, dtype=int)

    # Convert times to numpy datetime64 if not already
    if not np.issubdtype(times.dtype, np.datetime64):
        raise ValueError("times must be of dtype np.datetime64")

    if l_end_times is None:
        # define l_end_times based on the minimum of each start time + max_end_secs and the next start time (if it exists)
        if max_end_secs:
            max_end_secs = np.timedelta64(max_end_secs, "s")
            max_end_times = l_start_times + max_end_secs
            l_end_times = max_end_times.copy()
            l_end_times[:-1] = np.minimum(max_end_times[:-1], l_start_times[1:])
        # define l_start_times and l_end_times by taking an offset to the left and right of each l_start_time (i.e. the image time), and dealing with overlaps
        elif max_left_secs and max_right_secs:
            (labels, l_start_times, l_end_times) = spread_label_time(
                labels=labels,
                times=l_start_times,
                max_left_secs=max_left_secs,
                max_right_secs=max_right_secs,
            )

    l_i = 0
    t_i = 0
    while l_i < len(l_start_times) and t_i < len(times):
        l_start = l_start_times[l_i]
        l_end = l_end_times[l_i]
        label = labels[l_i]
        t = times[t_i]
        if t < l_start:
            t_i += 1
            continue
        if t <= l_end:  # inclusive version
            assigned_labels[t_i] = label
            t_i += 1
            continue
        else:
            l_i += 1
            continue

    return assigned_labels


def get_intensity_labels() -> LabelsData | None:
    """
    Get the intensity labels for the Capture24 dataset.
    """
    if C24_COMP_CSV.exists():
        c24_label_df = pd.read_csv(C24_COMP_CSV)
    else:
        raise FileNotFoundError("Get the C24 compendium labels from C24 repo.")

    # read in C24_INT_JSON (a json file of a dictionary)
    with open(C24_INT_JSON, "r") as f:
        c24_int_dict = json.load(f)

    def to_int_label(label: str):
        if label in c24_int_dict:
            return c24_int_dict[label]
        else:
            return UNDEFINED

    # create an intensity_label column in the c24_label_df dataframe by looking up the annotation label in the dictionary
    c24_label_df["intensity"] = c24_label_df["annotation"].map(to_int_label)

    # make intensity into integer labels
    outdoor_enc = intensity_label_encoder()
    c24_label_df[INTENSE_LAB] = outdoor_enc.transform(c24_label_df.intensity)

    part_labels = {}
    for part_id in c24_label_df.id.unique():
        part_c24_label_df = c24_label_df[c24_label_df[ID] == part_id]
        part_labels[part_id] = ParticipantLabels(
            labels=part_c24_label_df[INTENSE_LAB].values,
            start_times=part_c24_label_df["startTime"].values,
            end_times=part_c24_label_df["endTime"].values,
        )
    return LabelsData(part_labels=part_labels)


def get_outdoor_labels(dataset=C24) -> LabelsData | None:
    """
    Get the VLM labels for the dev and manual labels for the test set.
    """
    # Read in the test labels, and the VLM labels
    if dataset == C24:
        man_pkl = C24_MAN_ANNOT_PKL
        if C24_BLIP_ANNOT_PKL.exists():
            blip_annots = pd.read_pickle(C24_BLIP_ANNOT_PKL)
        else:
            raise FileNotFoundError(
                "Create BLIP annotations by running vlm_labelling.py"
            )
    elif dataset == ELSA:
        man_pkl = ELSA_MAN_ANNOT_PKL
        if ELSA_BLIP_ANNOT_PKL.exists() and ELSA_BLIP_CAR_PKL.exists():
            blip_annots = pd.read_pickle(ELSA_BLIP_ANNOT_PKL)
            car_annots = pd.read_pickle(ELSA_BLIP_CAR_PKL)
        else:
            raise FileNotFoundError(
                "Create BLIP annotations by running vlm_labelling.py"
            )
        # car adjustment - set images taken within a vehicle to be "indoors"
        cond = (car_annots.blip2_label == "yes") & (
            blip_annots.blip2_label == "outdoors"
        )
        blip_annots.loc[cond, "blip2_label"] = "indoors"
    else:
        raise ValueError(f"Data-set: {dataset} not recognised!")

    # Load in the pickles
    if man_pkl.exists():
        man_annots = pd.read_pickle(man_pkl)
    else:
        raise FileNotFoundError(
            "Process annotations by running vlm_label_validation.py"
        )

    # Make a label encoder for the annotations
    # unique annots in man_annots: indoor, outdoor, uncodeable, undefined, greenhouse
    man_annots.loc[man_annots["annotation"] == "greenhouse", "annotation"] = "indoor"

    # unique annots in blip_annots: indoors, outdoors (not the -s) - let's drop the trailing s
    blip_annots.blip2_label = blip_annots.blip2_label.str.rstrip("s")

    # encode as integers
    outdoor_enc = outdoor_label_encoder()
    blip_annots[OUT_LAB] = outdoor_enc.transform(blip_annots.blip2_label)
    man_annots[OUT_LAB] = outdoor_enc.transform(man_annots.annotation)

    # take subset of participants whose ids are in man_annots
    test_ids = set(man_annots.id.unique())
    dev_ids = set(blip_annots.id.unique()).difference(test_ids)
    # exclude test ids from blip_annots
    blip_annots = blip_annots[blip_annots.id.isin(dev_ids)]

    # Sort the arrays for downstream matching
    blip_annots.sort_values([ID, TIME], inplace=True)
    man_annots.sort_values([ID, "startTime"], inplace=True)

    # Compile labels for each participant
    part_labels = {}

    for part_id in test_ids:
        part_man_annots = man_annots[man_annots[ID] == part_id]
        part_labels[part_id] = ParticipantLabels(
            labels=part_man_annots[OUT_LAB].values,
            start_times=part_man_annots["startTime"].values,
            end_times=part_man_annots["endTime"].values,
        )

    for part_id in dev_ids:
        part_blip_annots = blip_annots[blip_annots[ID] == part_id]
        part_labels[part_id] = ParticipantLabels(
            labels=part_blip_annots[OUT_LAB].values,
            start_times=part_blip_annots[TIME].values,
            end_times=None,  # BLIP labels don't have explicit end times
        )

    return LabelsData(part_labels=part_labels, dev_ids=dev_ids, test_ids=test_ids)


def intensity_label_encoder():
    """
    Label encoder with the following classes:
    0: sedentary, 1: light, 2: moderate, 3: vigorous, 4: undefined
    """
    label_enc = LabelEncoder()
    label_enc.fit(UNIQ_INTENSITY_LABELS)
    return label_enc


def outdoor_label_encoder():
    """
    Label encoder with the following classes:
    0: indoor, 1: outdoor, 2: uncodeable, 3: undefined
    """
    label_enc = LabelEncoder()
    label_enc.fit(UNIQ_OUTDOOR_LABELS)
    return label_enc


def get_c24_id(fp: Path) -> int:
    """
    Get the ids from filepaths of the form 123.bin or 123.cwa.gz, where 123 is the id.
    """
    return int(fp.stem.split(".")[0])


def get_elsa_id(fp: Path) -> int:
    """
    Get the ids from filepaths of the form participant_1001_axivity_data.CWA.gz.
    We subtract 1000 so that the ids are in the range [1-85].
    """
    return int(fp.stem.split("_")[1]) - 1000


if __name__ == "__main__":
    main()
