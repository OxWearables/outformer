"""
Take in a .cwa file and output a .csv of outdoor_label, start_time, stop_times.
I also need a config file so that we can prepare the data and model as expected.
"""

import json
from pathlib import Path
from pprint import pp
from time import time
from typing import Tuple

import actipy
import hydra
import numpy as np
import pandas as pd
from lightning import seed_everything
from omegaconf import DictConfig, OmegaConf
from scipy.stats import mode

from outdoorlight.constants import *
from outdoorlight.features import (
    extract_acc_features,
    get_acc_feature_names,
    time_to_cartesian,
)
from outdoorlight.models.outformer import reload_predict_outformer
from outdoorlight.prep_light_dataset import (
    CWAProcessingConfig,
    ParticipantLabels,
    infer_sample_freq,
    linear_resample,
    mode_downsample,
    time_resample,
)
from outdoorlight.sslnet import embed_accel_sslnet
from outdoorlight.summary import summarise_window_predictions
from outdoorlight.utils import spread_label_time


@hydra.main(version_base=None, config_path=str(CFG_DIR), config_name="infer.yaml")
def main(cfg: DictConfig):
    preds = infer_outdoors(
        cwa_fp=cfg.cwa_fp,
        data_cfg=cfg.data,
        model_cfg=cfg.model,
        model_ckpt=cfg.model_ckpt,
        save_dir=cfg.save_dir,
    )


def infer_outdoors(
    cwa_fp: str,
    data_cfg: dict,
    model_cfg: dict,
    model_ckpt: str,
    save_dir: str,
):
    # convert resample to hz
    resample_light_hz = (
        None
        if data_cfg.resample_light_per_minute is None
        else data_cfg.resample_light_per_minute / 60.0
    )
    resample_temp_hz = (
        None
        if data_cfg.resample_temp_per_minute is None
        else data_cfg.resample_temp_per_minute / 60.0
    )
    resample_label_hz = (
        None
        if data_cfg.resample_label_per_minute is None
        else data_cfg.resample_label_per_minute / 60.0
    )
    print("Loading CWA...")
    pred_df, info = load_cwa(
        filepath=cwa_fp,
        lowpass_hz=data_cfg.lowpass_hz,
        calibrate_gravity=data_cfg.calibrate_gravity,
        detect_nonwear=data_cfg.detect_nonwear,
        actipy_resample_hz=data_cfg.actipy_resample_hz,
        window_secs=data_cfg.window_secs,
        window_stride_secs=data_cfg.window_stride_secs,
        token_secs=data_cfg.token_secs,
        drop_underfill_windows=data_cfg.drop_underfill_windows,
        drop_overfill_windows=data_cfg.drop_overfill_windows,
        resample_label_hz=resample_label_hz,
        resample_accel_hz=data_cfg.resample_accel_hz,
        resample_light_hz=resample_light_hz,
        resample_temp_hz=resample_temp_hz,
        log1_light=data_cfg.log1_light,
        min_max_scale_light=data_cfg.min_max_scale_light,
        min_max_scale_temp=data_cfg.min_max_scale_temp,
        cartesian_time=data_cfg.cartesian_time,
        acc_window_feats=data_cfg.acc_window_feats,
        acc_ssl_embeds=data_cfg.acc_ssl_embeds,
        batch_size=data_cfg.batch_size,
        num_workers=data_cfg.num_workers,
        device=data_cfg.device,
    )

    print("Making predictions...")
    preds = reload_predict_outformer(
        pred_data=pred_df,
        model_params=model_cfg,
        model_ckpt=model_ckpt,
    )

    # =========================== 2. Flatten predictions
    print("Reformatting predictions...")
    times = pred_df[TIME].to_numpy()
    times = np.stack(times).flatten()
    preds = preds.flatten()

    pred_df = pd.DataFrame(
        {
            "time": times,
            "outdoor": preds,
        }
    )

    # Group by id and time, take mode
    def mode_func(x):
        m = mode(x, keepdims=False)
        return m.mode

    pred_df = pred_df.groupby(["time"])["outdoor"].agg(mode_func).reset_index()

    # Summarise outdoors predictions
    sum_df = pred_df.set_index("time")
    summary = summarise_window_predictions(
        data=sum_df,
        labels=["outdoor"],
    )

    # This converts predictions from 30 second window based to event based
    labels, start_times, end_times = spread_label_time(
        labels=pred_df["outdoor"].to_numpy(),
        times=pred_df["time"].to_numpy(),
        max_left_secs=0,
        max_right_secs=60,
    )

    preds = pd.DataFrame(
        {
            "start_time": start_times,
            "end_times": end_times,
            "outdoor_label": labels,
        }
    )

    # =========== Save the summary and preds to some directory
    print("Saving predictions...")
    pid = str(Path(cwa_fp).stem.split(".")[0])
    save_dir = Path(save_dir)
    if not save_dir.exists():
        save_dir.mkdir(parents=True)

    # Save predictions as csv file
    preds.to_csv(Path(save_dir) / f"{pid}_outdoor_events.csv")

    # Save summary as json
    summary = {**info, **summary}
    with open(Path(save_dir) / f"{pid}_outdoor_summary.json", "w") as f:
        json.dump(summary, f, indent=4, cls=NpEncoder)

    print("Done!")
    return preds


def load_cwa(
    # Actipy processing
    filepath,
    lowpass_hz,
    calibrate_gravity,
    detect_nonwear,
    actipy_resample_hz,
    # Window creation
    window_secs,
    window_stride_secs,
    token_secs,
    drop_underfill_windows,
    drop_overfill_windows,
    # Data resampling
    resample_label_hz,  # still important for prediction hz
    resample_accel_hz,
    resample_light_hz,
    resample_temp_hz,
    # Creating time, accelerometer and other features
    log1_light,
    min_max_scale_light,
    min_max_scale_temp,
    cartesian_time,
    acc_window_feats,
    acc_ssl_embeds,
    batch_size,
    num_workers,
    device,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Processes a cwa.gz file for input to ML models.

    Returns:
        A pandas DataFrame with labeled accelerometer, light and temperature data.
    """
    # ========== 1. Read in the data with actipy, optionally downsampling and calibrating.
    data, info = actipy.read_device(
        str(filepath),
        lowpass_hz=lowpass_hz,
        calibrate_gravity=calibrate_gravity,
        detect_nonwear=detect_nonwear,
        resample_hz=actipy_resample_hz,
        verbose=True,
    )

    # Drop nan values
    data = data.dropna()

    # Work out some summary statisics of light and temperature
    light_temp_summary = summarise_window_predictions(
        data=data,
        labels=["light", "temperature"],
        prob_preds=False,
    )

    # Make time a column
    data = data.reset_index()  # pop the time index into a column

    # Working out statistics to scale the data
    min_light = None
    max_light = None
    light_scale = None
    if min_max_scale_light:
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

    #  =================== 2.a. No windowing, just return the data
    if window_secs is None:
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
        return data, {**info, **light_temp_summary}

    # 2.b.===============  Create strided windows of the data, and downsample each modality appropriately.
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
        START_TIME,
        TIME,
        LIGHT,
        TEMP,
        ACC_X,
        ACC_Y,
        ACC_Z,
    ]
    windows = {name: [] for name in mod_names}

    # Modalities which could get resampled or reshaped
    reshape_params = [
        (TIME, resample_label_hz, None),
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

    start = time()
    row100th = n_rows // 100
    while start_idx < n_rows:
        if start_idx % row100th:
            print(f"Creating windows...{start_idx / n_rows * 100:.0f}%", end="\r")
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

        # =================== Adding window data
        # Add start time - one per window
        windows[START_TIME].append(window_start)

        # ================ resample and reshape
        for name, target_len, n_tokens, token_len in mod_shapes:
            mod_data = window_data[name].to_numpy()
            if len(mod_data) != target_len:  # resample if not the target length
                if name == TIME:
                    mod_data = time_resample(mod_data, target_len=target_len)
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

    print(f"Creating windows... Done! ({time() - start:.1f}s)")

    # cartesian time
    if cartesian_time:
        time_feats_df = windows_df[TIME].apply(time_to_cartesian)
        time_feats_df = pd.DataFrame.from_records(time_feats_df)

        # Merge back into the original dataframe
        windows_df = pd.concat([windows_df, time_feats_df], axis=1)

    # Optionally embed the accelerometer windows using the SSLNet model
    if acc_ssl_embeds:
        print("Embedding accelerometer data...")

        # shape: (n_windows, tokens_per_window, 3, readings_per_token)
        accel = np.stack(
            [
                np.stack(
                    windows_df[col].to_numpy()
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

        windows_df[ACC_EMBEDS] = list(accel_embeds)

    return windows_df, {**info, **light_temp_summary}


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if pd.isnull(obj):  # handles pandas NAType
            return np.nan
        return json.JSONEncoder.default(self, obj)


if __name__ == "__main__":
    main()
