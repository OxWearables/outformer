"""
Features for time-series data.
Taken from https://github.com/OxWearables/stepcount/blob/main/src/stepcount/features.py

Currently, the butterfil requires the sample rate to be at 10Hz or greater.
And the minimum number of readings mjust be 15.
"""

from typing import Dict, List

import numpy as np
import scipy.signal as signal
import scipy.stats as stats
import statsmodels.tsa.stattools as stattools
from scipy.ndimage import median_filter

from outdoorlight.constants import *


# =================== Getting feature names ============
def get_feature_names(feat_name_list: list | dict):
    """
    Check that the feature_name_list only contains values in FEAT_NAMES.
    If acc_feats appears, replace it with the actual features from get_acc_feature_names(), and
    if cartesian_time appears, replace with the names from get_cartesian_time_names().
    """
    # If dictionary, create list out of keys which are true
    if isinstance(feat_name_list, dict):
        feat_name_list = [k for k, v in feat_name_list.items() if v]

    # Ensure all feature names are valid
    invalid_feats = [f for f in feat_name_list if f not in FEAT_NAMES]
    if invalid_feats:
        raise ValueError(f"Invalid feature names found: {invalid_feats}")

    feature_names = []
    for feat in feat_name_list:
        if feat == ACC_FEATS:
            feature_names.extend(get_acc_feature_names())
        elif feat == CART_TIME:
            feature_names.extend(get_cartesian_time_names())
        else:
            feature_names.append(feat)

    return feature_names


# ==================== Time features ====================
def time_to_cartesian(datetime_array: np.ndarray) -> Dict[str, float]:
    """
    Encode time of day and day of year using sine(f) and cosine(f) of the fraction f of the day and year that has passed.
    """
    # Try to convert to datetime64[ns] if not already
    try:
        if not isinstance(datetime_array, np.ndarray):
            datetime_array = np.array(datetime_array, dtype="datetime64[ns]")
        if datetime_array.dtype != "datetime64[ns]":
            datetime_array = datetime_array.astype("datetime64[ns]")
    except Exception as e:
        raise ValueError(
            "Input must be a datetime64[ns] array or convertible to it."
        ) from e

    # Constants
    seconds_in_day = 24 * 60 * 60
    days_in_year = 365

    # Convert datetime64 array to seconds since midnight and day of year
    seconds_since_midnight = (
        datetime_array - datetime_array.astype("datetime64[D]")
    ) / np.timedelta64(1, "s")
    day_of_year = datetime_array.astype("datetime64[D]").astype(int) % 365 + 1

    # Encode time of day
    time_day_sin = np.sin(2 * np.pi * seconds_since_midnight / seconds_in_day)
    time_day_cos = np.cos(2 * np.pi * seconds_since_midnight / seconds_in_day)

    # Encode day of year
    time_year_sin = np.sin(2 * np.pi * day_of_year / days_in_year)
    time_year_cos = np.cos(2 * np.pi * day_of_year / days_in_year)

    # Create a dictionary to hold the features
    features = {
        "time_day_sin": time_day_sin,
        "time_day_cos": time_day_cos,
        "time_year_sin": time_year_sin,
        "time_year_cos": time_year_cos,
    }
    return features


def get_cartesian_time_names() -> List[str]:
    """
    Hacky way to get the list of feature names
    """
    # Create a dummy datetime array
    dummy_datetime = np.array(
        ["2023-01-01T00:00:00", "2023-01-01T12:00:00"], dtype="datetime64[ns]"
    )

    # Extract features
    features = time_to_cartesian(dummy_datetime)

    # Return the keys as a list
    return list(features.keys())


# ==================== Accelerometer features ====================
def extract_acc_features(xyz, sample_rate: int = 100) -> Dict[str, float]:
    """
    Extract commonly used HAR time-series features. xyz is a window of shape (N,3).
    We assume the window is a few seconds, so like 1, 5, 10 or 30 seconds.
    """
    if len(xyz) == 0:
        return {}

    if np.isnan(xyz).any():
        return {}

    feats = {}

    v = np.linalg.norm(xyz, axis=1)
    v = median_filter(v, size=5, mode="nearest")
    v = v - 1  # detrend: "remove gravity"
    v = np.clip(v, -2, 2)  # clip abnormaly high values

    # Moments features
    # feats.update(moments_features(v, sample_rate))

    # Quantile features
    feats.update(quantile_features(v, sample_rate))

    # Autocorrelation features
    # feats.update(autocorr_features(v, sample_rate))

    # Spectral features
    # feats.update(spectral_features(v, sample_rate))

    # FFT features
    feats.update(fft_features(v, sample_rate))

    # Peak features
    # feats.update(peaks_features(v, sample_rate))

    return feats


def moments_features(v, sample_rate=None) -> Dict[str, float]:
    """Moments"""
    avg = np.mean(v)
    std = np.std(v)
    if std > 0.01:
        skew = np.nan_to_num(stats.skew(v))
        kurt = np.nan_to_num(stats.kurtosis(v))
    else:
        skew = kurt = 0
    feats = {
        "avg": avg,
        "std": std,
        "skew": skew,
        "kurt": kurt,
    }
    return feats


def quantile_features(v, sample_rate=None) -> Dict[str, float]:
    """Quantiles (min, 25th, med, 75th, max)"""
    feats = {}
    feats["min"], feats["q25"], feats["med"], feats["q75"], feats["max"] = np.quantile(
        v, (0, 0.25, 0.5, 0.75, 1)
    )
    return feats


def autocorr_features(v, sample_rate) -> Dict[str, float]:
    """Autocorrelation features"""
    # raise error is sample rate is not a number
    if not isinstance(sample_rate, (int, float)):
        raise ValueError("Sample rate must be a number.")

    with np.errstate(divide="ignore", invalid="ignore"):  # ignore invalid div warnings
        u = np.nan_to_num(stattools.acf(v, nlags=2 * sample_rate))

    peaks, _ = signal.find_peaks(u, prominence=0.1)
    if len(peaks) > 0:
        acf_1st_max_loc = peaks[0]
        acf_1st_max = u[acf_1st_max_loc]
        acf_1st_max_loc /= sample_rate  # in secs
    else:
        acf_1st_max = acf_1st_max_loc = 0.0

    valleys, _ = signal.find_peaks(-u, prominence=0.1)
    if len(valleys) > 0:
        acf_1st_min_loc = valleys[0]
        acf_1st_min = u[acf_1st_min_loc]
        acf_1st_min_loc /= sample_rate  # in secs
    else:
        acf_1st_min = acf_1st_min_loc = 0.0

    acf_zeros = np.sum(np.diff(np.signbit(u)))

    feats = {
        "acf_1st_max": acf_1st_max,
        "acf_1st_max_loc": acf_1st_max_loc,
        "acf_1st_min": acf_1st_min,
        "acf_1st_min_loc": acf_1st_min_loc,
        "acf_zeros": acf_zeros,
    }

    return feats


def spectral_features(v, sample_rate) -> Dict[str, float]:
    """Spectral entropy, average power, dominant frequencies"""

    feats = {}

    freqs, powers = signal.periodogram(
        v, fs=sample_rate, detrend="constant", scaling="density"
    )
    powers /= len(v) / sample_rate  # unit/sec

    feats["pentropy"] = stats.entropy(powers[powers > 0])
    feats["power"] = np.sum(powers)

    peaks, _ = signal.find_peaks(powers)
    peak_powers = powers[peaks]
    peak_freqs = freqs[peaks]
    peak_ranks = np.argsort(peak_powers)[::-1]

    TOPN = 3
    feats.update({f"f{i + 1}": 0 for i in range(TOPN)})
    feats.update({f"p{i + 1}": 0 for i in range(TOPN)})
    for i, j in enumerate(peak_ranks[:TOPN]):
        feats[f"f{i + 1}"] = peak_freqs[j]
        feats[f"p{i + 1}"] = peak_powers[j]

    return feats


def fft_features(v, sample_rate, nfreqs=5) -> Dict[str, float]:
    """Power of frequencies 0Hz, 1Hz, 2Hz, ... using Welch's method"""

    _, powers = signal.welch(
        v,
        fs=sample_rate,
        nperseg=sample_rate,
        noverlap=sample_rate // 2,
        detrend="constant",
        scaling="density",
        average="median",
    )

    feats = {f"fft{i}": powers[i] for i in range(nfreqs + 1)}

    return feats


def peaks_features(v, sample_rate) -> Dict[str, float]:
    """Features of the signal peaks"""

    feats = {}
    u = butterfilt(v, 5, fs=sample_rate)  # lowpass 5Hz
    peaks, peak_props = signal.find_peaks(
        u, distance=0.2 * sample_rate, prominence=0.25
    )
    feats["npeaks"] = len(peaks) / (len(v) / sample_rate)  # peaks/sec
    if len(peak_props["prominences"]) > 0:
        feats["peaks_avg_promin"] = np.mean(peak_props["prominences"])
        feats["peaks_min_promin"] = np.min(peak_props["prominences"])
        feats["peaks_max_promin"] = np.max(peak_props["prominences"])
    else:
        feats["peaks_avg_promin"] = feats["peaks_min_promin"] = feats[
            "peaks_max_promin"
        ] = 0

    return feats


def butterfilt(x, cutoffs, fs, order=4, axis=0) -> Dict[str, float]:
    """Butterworth filter"""
    nyq = 0.5 * fs
    if isinstance(cutoffs, tuple):
        hicut, lowcut = cutoffs
        if hicut > 0:
            btype = "bandpass"
            Wn = (hicut / nyq, lowcut / nyq)
        else:
            btype = "low"
            Wn = lowcut / nyq
    else:
        btype = "low"
        Wn = cutoffs / nyq
    sos = signal.butter(order, Wn, btype=btype, analog=False, output="sos")
    y = signal.sosfiltfilt(sos, x, axis=axis)
    return y


def get_acc_feature_names() -> List[str]:
    """Hacky way to get the list of feature names"""

    feats = extract_acc_features(np.zeros((16, 3)), 11)
    return list(feats.keys())
