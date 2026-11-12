"""
Taken from https://github.com/OxWearables/actinet/tree/master

Module to generate overall activity summary from epoch data.
"""

import datetime
import re
from pprint import pp
from time import time
from typing import List

import numpy as np
import pandas as pd
import scipy.stats as stats  # maybe from scipy import stats


def main():
    """
    Generate 7 days of prediction data.
    day one, 0/6ths entries are ones
    day two, 1/6ths entires are ones
    ... etc
    day 7, 6/6ths entries are ones
    """
    # Create index of 7 days every 30 seconds
    dates = pd.date_range(start="2025-08-20", end="2025-08-27", freq="30s")
    zeros = np.zeros(len(dates))
    n_per_day = 2 * 60 * 24

    for i in range(7):
        start = int(i * n_per_day)
        stop = int(start + (i / 6 * n_per_day))
        zeros[start:stop] = 1

    data = pd.DataFrame(
        {
            "time": dates,
            "preds": zeros,
        }
    )
    data.set_index("time", inplace=True)

    summary = summarise_window_predictions(
        data=data,
        labels=["preds"],
    )
    pp(summary)


def summarise_window_predictions(
    data: str | pd.DataFrame,
    labels: List[str],
    verbose: bool = True,
    downsample: str = "1min",
    prob_preds: bool = True,
):
    """
    Calculate overall activity summary from predicted activity label data.
    This is achieved by:
    1) calculate imputation values to replace nans
    2) derive main movement summaries (overall, weekday/weekend, and hour)

    :param str data: Input csv.gz file or pandas dataframe of processed epoch data
    :param list(str) labels: Activity state labels
    :param bool verbose: Print verbose output
    :param str downsample: Downsample the timeseries data by averaging readings over this window size to speed up calculating the mean
    :param bool prob_preds: Whether the predictions are normalized to [0,1]. If not, quantifying the number of "hours" where a label = 1 does not make sense, for instance when the predicion is temperature.

    :return: A summary of the activity.
    :rtype: dict

    """
    if isinstance(data, str):
        data = pd.read_csv(
            data,
            index_col=["time"],
            parse_dates=["time"],
            date_parser=date_parser,
        )

    data = data[labels].copy()

    # Get start day
    startTime = data.index[0]
    summary = {}
    summary["FirstDay(0=mon,6=sun)"] = startTime.weekday()

    # Overall stats (no padding, i.e. only within recording period)
    overallStats = data.apply(["mean", "std"])
    for col in overallStats:
        summary[f"{col}-overall-avg"] = overallStats[col].loc["mean"]
        summary[f"{col}-overall-sd"] = overallStats[col].loc["std"]

    # Resample to 1 minute averages since we never require more granualar data than this - this cold be more agreesive
    data = data.resample(downsample).mean()
    freq = infer_freq(data.index)

    if prob_preds:
        # Hours of activity for each recorded day - assumes that each entry is whether that activity was being done in that time period or not
        epochPeriod = freq.total_seconds()
        dailyStats = (
            data.astype("float").groupby(data.index.date).sum() * epochPeriod / 3600
        ).reset_index(drop=True)

        for i, row in dailyStats.iterrows():
            for col in labels:
                summary[f"day{i}-recorded-{col}(hrs)"] = row.loc[col]

    # In the following, we resample, pad and impute the data so that we have a
    # multiple of 24h for the stats calculations
    data = imputeMissing(data.astype("float"))

    dayOfWeekStats = data.groupby([data.index.weekday, data.index.hour]).mean()
    dayOfWeekStats.index = dayOfWeekStats.index.set_levels(
        dayOfWeekStats.index.levels[0]
        .to_series()
        .replace({0: "mon", 1: "tue", 2: "wed", 3: "thu", 4: "fri", 5: "sat", 6: "sun"})
        .to_list(),
        level=0,
    )
    dayOfWeekStats.index.set_names(["DayOfWeek", "Hour"], inplace=True)

    # Week stats
    for col, value in dayOfWeekStats.mean().items():
        summary[f"{col}-week-avg"] = value

    # Stats by day of week (Mon, Tue, ...)
    for col, stats in dayOfWeekStats.groupby(level=0).mean().to_dict().items():
        for dayOfWeek, value in stats.items():
            summary[f"{col}-{dayOfWeek}-avg"] = value

    # Stats by hour of day
    for col, stats in dayOfWeekStats.groupby(level=1).mean().to_dict().items():
        for hour, value in stats.items():
            summary[f"{col}-hourOfDay-{hour}-avg"] = value

    weekdayOrWeekendStats = dayOfWeekStats.groupby(
        [
            dayOfWeekStats.index.get_level_values("DayOfWeek").str.contains("sat|sun"),
            dayOfWeekStats.index.get_level_values("Hour"),
        ]
    ).mean()
    weekdayOrWeekendStats.index = weekdayOrWeekendStats.index.set_levels(
        weekdayOrWeekendStats.index.levels[0]
        .to_series()
        .replace({True: "Weekend", False: "Weekday"})
        .to_list(),
        level=0,
    )
    weekdayOrWeekendStats.index.set_names(["WeekdayOrWeekend", "Hour"], inplace=True)

    # Weekday/weekend stats
    for col, stats in weekdayOrWeekendStats.groupby(level=0).mean().to_dict().items():
        for weekdayOrWeekend, value in stats.items():
            summary[f"{col}-{weekdayOrWeekend.lower()}-avg"] = value

    # Stats by hour of day AND by weekday/weekend
    for col, stats in weekdayOrWeekendStats.to_dict().items():
        for key, value in stats.items():
            weekdayOrWeekend, hour = key
            summary[f"{col}-hourOf{weekdayOrWeekend}-{hour}-avg"] = value

    # Stats over day versus night
    data["Daytime"] = assign_time_of_day(data.index)
    daytime_group_stats = data.groupby("Daytime")[labels].mean()

    for time_of_day, row in daytime_group_stats.iterrows():
        for col in labels:
            summary[f"{col}-timeOfDay-{time_of_day}-avg"] = row[col]

    return summary


def imputeMissing(data, extrapolate=True):
    """Impute missing/nonwear segments

    Impute non-wear data segments using the average of similar time-of-day values on different days of the measurement.
    This imputation accounts for potential wear time diurnal bias where, for example,
    if the device was systematically less worn during sleep in an individual,
    the crude average vector magnitude during wear time would be a biased
    overestimate of the true average. See
    https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0169649#sec013

    :param pandas.DataFrame e: Pandas dataframe of epoch data
    :param bool verbose: Print verbose output

    :return: Update DataFrame <e> columns nan values with time-of-day imputation
    :rtype: void
    """
    if extrapolate:
        # padding at the boundaries to have full 24h
        freq = infer_freq(data.index)  # get freq of predictions to determine resolution
        data = data.reindex(
            pd.date_range(
                data.index[0].floor("D"),
                data.index[-1].ceil("D"),
                freq=freq,
                inclusive="left",
                name="time",
            ),
            method="nearest",
            tolerance=pd.Timedelta("1m"),
            limit=1,
        )

    def fillna(subframe):
        # Transform will first pass the subframe column-by-column as a Series.
        # After passing all columns, it will pass the entire subframe again as a DataFrame.
        # Processing the entire subframe is optional (return value can be omitted). See 'Notes' in transform doc.
        if isinstance(subframe, pd.Series):
            x = subframe.to_numpy()
            nan = np.isnan(x)
            nanlen = len(x[nan])
            if 0 < nanlen < len(x):  # check x contains a NaN and is not all NaN
                x[nan] = np.nanmean(x)
                return x  # will be cast back to a Series automatically
            else:
                return subframe

    data = (
        data
        # first attempt imputation using same day of week
        .groupby([data.index.weekday, data.index.hour, data.index.minute])
        .transform(fillna)
        # then try within weekday/weekend
        .groupby([data.index.weekday >= 5, data.index.hour, data.index.minute])
        .transform(fillna)
        # finally, use all other days
        .groupby([data.index.hour, data.index.minute])
        .transform(fillna)
    )

    return data


def assign_time_of_day(index: pd.DatetimeIndex) -> pd.Series:
    times = index.time
    # Convert to seconds since midnight
    seconds = np.array([t.hour * 3600 + t.minute * 60 + t.second for t in times])

    day_start = 7 * 3600 + 30 * 60  # 07:30
    day_end = 20 * 3600 + 30 * 60  # 20:30
    night_start = 0 * 3600 + 30 * 60  # 00:30
    night_end = 6 * 3600  # 06:00

    conditions = [
        (seconds >= day_start) & (seconds < day_end),
        (seconds >= night_start) & (seconds < night_end),
        (seconds >= night_end) & (seconds < day_start),
        (seconds >= day_end) | (seconds < night_start),
    ]
    choices = ["day", "night", "early_morning", "late_evening"]

    return pd.Series(np.select(conditions, choices, default="unknown"), index=index)


def infer_freq(x):
    """Like pd.infer_freq but more forgiving"""
    diffs = np.diff(x)
    values, counts = np.unique(diffs, return_counts=True)
    freq = pd.Timedelta(values[counts.argmax()])
    return freq


def toScreen(msg, verbose=True):
    """
    Print msg str prepended with current time

    :param str mgs: Message to be printed to screen
    :return: None. Prints msg str prepended with current time.
    """
    if verbose:
        timeFormat = "%Y-%m-%d %H:%M:%S"
        print(f"\n{datetime.datetime.now().strftime(timeFormat)}\t{msg}")


def date_parser(t):
    """
    Parse date a date string of the form e.g.
    2020-06-14 19:01:15.123+0100 [Europe/London]
    """
    tz = re.search(r"(?<=\[).+?(?=\])", t)
    if tz is not None:
        tz = tz.group()
    t = re.sub(r"\[(.*?)\]", "", t)
    return pd.to_datetime(t, utc=True).tz_convert(tz)


if __name__ == "__main__":
    main()
