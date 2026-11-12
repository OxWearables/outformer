"""
Calculate performance metrics for VLM labels.
"""

from glob import glob
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from outdoorlight.constants import *


def main():
    """
    Out of all the images that could be annotated, we compute overall performance metrics, and per participant metrics.
    Some participants did not have any outdoor images, so we add a dummy outdoor image to their set.
    We calculate the confusion matrix, kappa score, accuracy, F1 score, recall and precision for each participant, for indoor and outdoor images.

    We plot 25 examples of misclassified images.

    We also tally how many of the uncodeable images are mapped to indoor and outdoor.
    """
    drop_no_outdoor = True
    # C24 Prepare manually labelled dataframe
    if not C24_MAN_ANNOT_PKL.exists():
        # Combine annotation CSVs into one dataframe
        man_annots = process_c24_annotations()
        # Save
        man_annots.to_pickle(C24_MAN_ANNOT_PKL)

    # Merge C24 blip and manual annotations
    if not C24_MERGE_ANNOT_PKL.exists():
        blip_annots = pd.read_pickle(C24_BLIP_ANNOT_PKL)
        man_annots = pd.read_pickle(C24_MAN_ANNOT_PKL)

        blip_annots.rename(
            columns={
                "annotation": "comp_annot",
            },
            inplace=True,
        )

        c24_merge_df = merge_annotations(blip_annots, man_annots)
        c24_merge_df.dropna(subset="annotation", inplace=True)
        c24_merge_df.to_pickle(C24_MERGE_ANNOT_PKL)

    # ======================  C24 Reload and assess performance
    c24_merge_df = pd.read_pickle(C24_MERGE_ANNOT_PKL)

    # Explort ids, image_paths, manual labels and blip labels
    c24_man_label = c24_merge_df.annotation.to_numpy()
    blip_label_with_s = c24_merge_df.blip2_label.to_numpy()
    img_paths = c24_merge_df.path.to_numpy()
    ids = c24_merge_df.id.to_numpy()

    blip_label = np.array(
        [label[:-1] for label in blip_label_with_s]
    )  # by default, the blip labels have an 's' at the end

    uncodeable_mask = (c24_man_label == "uncodeable") | (c24_man_label == "undefined")

    ids_c = ids[~uncodeable_mask]
    img_paths_c = img_paths[~uncodeable_mask]
    y_pred = blip_label[~uncodeable_mask]
    y = c24_man_label[~uncodeable_mask]

    calc_perf(
        y=y,
        y_pred=y_pred,
        ids=ids_c,
        drop_no_outdoor=drop_no_outdoor,
        img_paths=img_paths_c,
    )

    # Look into images that could not be annotated and what they were annotated
    y_pred_unc = blip_label[uncodeable_mask]
    print(f"Number of uncodeable images: {len(y_pred_unc)}")
    print(f"- labelled indoor by BLIP2: {np.sum(y_pred_unc=='indoor')}")
    print(f"- labelled outdoor by BLIP2: {np.sum(y_pred_unc=='outdoor')}")

    # ========================== ELSA Reload and assess
    # ELSA prepare manually labelled dataframe
    if not ELSA_MAN_ANNOT_PKL.exists():
        man_annots = process_elsa_annotations()
        man_annots.to_pickle(ELSA_MAN_ANNOT_PKL)

    # Merge C24 blip and manual annotations
    if not ELSA_MERGE_ANNOT_PKL.exists():
        blip_annots = pd.read_pickle(ELSA_BLIP_ANNOT_PKL)
        # car adjustment - set images taken within a vehicle to be "indoors"
        car_df = pd.read_pickle(ANOT_DIR / "elsa_Question_Was_this_im.pkl")
        cond = (car_df.blip2_label == "yes") & (blip_annots.blip2_label == "outdoors")
        blip_annots.loc[cond, "blip2_label"] = "indoors"
        # end car adjustment
        man_annots = pd.read_pickle(ELSA_MAN_ANNOT_PKL)
        elsa_merge_df = merge_annotations(blip_annots, man_annots)
        elsa_merge_df.dropna(subset="annotation", inplace=True)
        elsa_merge_df.to_pickle(ELSA_MERGE_ANNOT_PKL)

    # ======================  ELSA Reload and assess performance
    elsa_merge_df = pd.read_pickle(ELSA_MERGE_ANNOT_PKL)

    # Explort ids, image_paths, manual labels and blip labels
    elsa_man_label = elsa_merge_df.annotation.to_numpy()
    blip_label_with_s = elsa_merge_df.blip2_label.to_numpy()
    img_paths = elsa_merge_df.path.to_numpy()
    ids = elsa_merge_df.id.to_numpy()

    blip_label = np.array(
        [label[:-1] for label in blip_label_with_s]
    )  # by default, the blip labels have an 's' at the end

    uncodeable_mask = (elsa_man_label == "uncodeable") | (elsa_man_label == "undefined")

    ids_c = ids[~uncodeable_mask]
    img_paths_c = img_paths[~uncodeable_mask]
    y_pred = blip_label[~uncodeable_mask]
    y = elsa_man_label[~uncodeable_mask]

    calc_perf(
        y=y,
        y_pred=y_pred,
        ids=ids_c,
        drop_no_outdoor=drop_no_outdoor,
        img_paths=img_paths_c,
    )

    # Look into images that could not be annotated and what they were annotated
    y_pred_unc = blip_label[uncodeable_mask]
    print(f"Number of uncodeable images: {len(y_pred_unc)}")
    print(f"- labelled indoor by BLIP2: {np.sum(y_pred_unc=='indoor')}")
    print(f"- labelled outdoor by BLIP2: {np.sum(y_pred_unc=='outdoor')}")


def calc_perf(y, y_pred, ids, drop_no_outdoor, img_paths):
    # performance across all participants
    c_mat = confusion_matrix(y, y_pred, labels=["indoor", "outdoor"])
    print(c_mat)
    kappa = cohen_kappa_score(y, y_pred)
    print(f"Kappa score: {kappa}")
    accuracy = np.sum(c_mat.diagonal()) / np.sum(c_mat)
    print(f"Accuracy: {accuracy}")
    f1s = f1_score(y, y_pred, average=None)
    print(f"F1 class: {f1s}")
    recall = recall_score(y, y_pred, average=None)
    print(f"Recall class: {recall}")
    precision = precision_score(y, y_pred, average=None)
    print(f"Precision class: {precision}")

    # work out per participant metrcs
    kappa_scores = []
    f1_indoor = []
    f1_outdoor = []
    n_indoors = []
    n_outdoors = []
    c_mats = []
    for id in np.unique(ids):
        mask = ids == id
        p_y = y[mask]
        p_y_pred = y_pred[mask]

        # some participants did not have any outdoor images
        n_outdoor = np.sum(p_y == "outdoor")
        if n_outdoor == 0 and drop_no_outdoor:
            continue

        n_indoors.append(np.sum(p_y == "indoor"))
        n_outdoors.append(n_outdoor)

        if n_outdoor == 0:  # if no outdoor images, add a dummy outdoor image
            p_y = np.append(p_y, "outdoor")
            p_y_pred = np.append(p_y_pred, "outdoor")

        kappa = cohen_kappa_score(p_y, p_y_pred)
        kappa_scores.append(kappa)
        f1 = f1_score(p_y, p_y_pred, average=None)
        f1_indoor.append(f1[0])
        f1_outdoor.append(f1[1])
        c_mat = confusion_matrix(p_y, p_y_pred, labels=["indoor", "outdoor"])
        c_mats.append(c_mat)

    # Print out metrics
    metrics = {
        "kappa": kappa_scores,
        "f1 indoor": f1_indoor,
        "f1 outdoor": f1_outdoor,
        "n indoor": n_indoors,
        "n outdoor": n_outdoors,
    }

    print("Number of participants:", len(kappa_scores))
    for name, metric in metrics.items():
        print(name, "==============")
        five_num(metric)

    # Plot examples of miscalssified images
    misclass_mask = y != y_pred
    misclass_img_paths = img_paths[misclass_mask]
    misclass_y = y[misclass_mask]
    misclass_y_pred = y_pred[misclass_mask]

    # plot 25 misclassified images
    fig, axs = plt.subplots(5, 5, figsize=(10, 10))
    for i, (img_path, y, y_pred) in enumerate(
        zip(misclass_img_paths, misclass_y, misclass_y_pred)
    ):
        if i == 25:
            break
        img = Image.open(img_path)
        ax = axs[i // 5, i % 5]
        ax.imshow(img)
        ax.set_title(f"True: {y}\nPred: {y_pred}")
        ax.axis("off")


def five_num(vector, dps=2):
    # print 5 number summary and plot a boxplot of the vector data
    print(f"Min: {np.min(vector):.{dps}f}", end=" ")
    print(f"Q1: {np.quantile(vector, 0.25):.{dps}f}", end=" ")
    print(f"Median: {np.median(vector):.{dps}f}", end=" ")
    print(f"Q3: {np.quantile(vector, 0.75):.{dps}f}", end=" ")
    print(f"Max: {np.max(vector):.{dps}f}")


def plot_heatmap(c_mat, title=""):
    fig, ax = plt.subplots(figsize=(3, 3))
    im = ax.imshow(c_mat, cmap="Blues")

    # Show all ticks and label them with the respective list entries
    ax.set_xticks(np.arange(2), labels=["indoor", "outdoor"])
    ax.set_yticks(np.arange(2), labels=["indoor", "outdoor"])

    # Rotate the tick labels and set their alignment.
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Loop over data dimensions and create text annotations.
    for i in range(2):
        for j in range(2):
            colour = "black"
            if c_mat[i, j] == np.max(c_mat):
                colour = "white"
            text = ax.text(j, i, c_mat[i, j], ha="center", va="center", color=colour)

    ax.set_title(title)
    fig.tight_layout()

    return fig, ax


def merge_annotations(
    df_blip: pd.DataFrame,
    df_annots: pd.DataFrame,
    tolerance: np.timedelta64 = np.timedelta64(6, "h"),
) -> pd.DataFrame:
    """
    Expects an image dataframe with "id" and "time" columns
    and a annotation dataframe with "id", "startTime", "endTime" and "annotation" columns.
    It then matches each image with the annotation that has the same id, and where the image
    time stamp falls within the annotation time frame (startTime <= "time" <= endTime).
    Images which we cannot find annotations for are given None as their annotation.

    Sometimes, endTime is automatically inferred, even if an activity wasn't actually carried on until the endTime.
    We use tolerance to only apply labels for a certain amount of time - by default 6 hours.

    The strategy of this merge is to carry forward the last available annotation.

    Columns of returned dataframe are "id", "time", "path" and "annotation"
    """
    # sort the two data-frames
    df_blip = df_blip.sort_values(["id", "time"])
    df_annots = df_annots.sort_values(["id", "startTime"])

    df_img_annot = df_blip.assign(annotation=None)  # initially all annotations are None

    im_i = 0
    an_i = 0

    while im_i < len(df_blip) and an_i < len(df_annots):
        im_row = df_blip.iloc[im_i]
        annot_row = df_annots.iloc[an_i]

        if not (im_i % 1000):
            print(f"{im_i}/{len(df_blip)} annots processed", end="\r")

        if im_row["id"] == annot_row["id"]:  # first check IDs match
            # now check whether the current img's timestamp falls within the time frame of the current annotation

            if (im_row["time"] >= annot_row["startTime"]) and (
                im_row["time"] <= annot_row["endTime"]
            ):
                if im_row["time"] - annot_row["startTime"] > tolerance:
                    an_i += 1  # annotation no longer valid

                else:
                    df_img_annot.at[df_img_annot.index[im_i], "annotation"] = annot_row[
                        "annotation"
                    ]
                    im_i += 1  # go to next image

            elif im_row["time"] > annot_row["endTime"]:  # will get here
                an_i += 1  # go to next annotation

            elif im_row["time"] < (
                annot_row["startTime"]
            ):  # will get here if there are un-annotated images preceeding the first annotation
                im_i += 1  # go to next image

            else:
                break  # should definitely not get here

        elif im_row["id"] > annot_row["id"]:
            an_i += 1
        else:  # ==> im_row['id'] < annot_row['id']:
            im_i += 1

    return df_img_annot


def process_elsa_annotations(n_processes: int = 10) -> pd.DataFrame:
    """
    Takes the folder of folders of .csv files and creates a pandas dataframe with the same columns as process_c24_annotations.
    """
    # Get annotations paths
    annot_paths = glob(ELSA_MAN_ANNOT_PATH_FMT)

    annot_dfs = []
    with Pool(n_processes) as p:
        annot_dfs = p.map(extract_elsa_annotation, annot_paths)

    annot_df = pd.concat(annot_dfs)
    annot_df.sort_values(["id", "startTime"], inplace=True)

    return annot_df


def extract_elsa_annotation(filepath: str) -> pd.DataFrame:
    """
    Takes in an annotation .csv file given by the filepath and returns a pandas DataFrame with the following columns:
    - "id":         the participant id
    - "startTime":  the start time
    - "endTime":    the end time
    - "annotation": the annotation
    - "annotator":  the annotator
    Args:
        filepath : the path to the annotation file
    Returns:
        A pandas DataFrame

    Data annotated by Abram Schonfeldt on a subset of the ELSA dataset.
    """
    time_format = "%Y-%m-%dT%H:%M:%S"  # Technically there are .000Z at the end

    annotator = "abram"

    annot_df = pd.read_csv(filepath)

    annot_df.rename(
        columns={
            "start_time": "startTime",
            "end_time": "endTime",
            "label": "annotation",
        },
        inplace=True,
    )

    # Apply cleaning + parsing to both startTime and endTime
    for col in ["startTime", "endTime"]:
        annot_df[col] = annot_df[col].astype(str).str.slice(0, 19)
        annot_df[col] = pd.to_datetime(
            annot_df[col],
            format=time_format,
        )

    # create ID column
    annot_df["id"] = (
        int(filepath.split("/")[-2].split("_")[-1]) - 1000
    )  # e.g. participant_1001

    # add who annotated it
    annot_df["annotator"] = annotator

    # Sort by ID and startTime
    annot_df = annot_df.sort_values(["id", "startTime"])

    return annot_df[["id", "startTime", "endTime", "annotation", "annotator"]]


def process_c24_annotations(n_processes: int = 10) -> pd.DataFrame:
    """
    Takes the folder of .csv files under annotations/c24_manual_annotations
    and creates a pandas dataframes.
    Args:
        n_processes : number of processes used when extracting annotations.
    Returns:
        A pandas DataFrame
    """
    # Get list of annotations
    annot_folders = glob(C24_MAN_ANNOT_PATH_FMT)

    # Process each annotation file and save to list
    annot_dfs = []
    with Pool(n_processes) as p:
        annot_dfs = p.map(extract_c24_annotation, annot_folders)

    annot_df = pd.concat(annot_dfs)  # makes one big annotation df

    # Sort by ID and startTime
    annot_df = annot_df.sort_values(["id", "startTime"])

    return annot_df


def extract_c24_annotation(filepath: str) -> pd.DataFrame:
    """
    Takes in an annotation .csv file given by the filepath and returns a pandas DataFrame with the following columns:
    - "id":         the participant id
    - "startTime":  the start time
    - "endTime":    the end time
    - "annotation": the annotation
    - "annotator":  the annotator
    Args:
        filepath : the path to the annotation file
    Returns:
        A pandas DataFrame

    Data annotated by Laura Brocklebank on a subset of the C24 dataset. We want to figure out if the annotations timestamps align
    with the camera annotation timestamps, even during daylight saving hours.
    """
    time_format = "%Y-%m-%dT%H:%M:%S"  # Technically there are .000Z at the end

    annotator = "laura"

    annot_df = pd.read_csv(filepath)

    # Apply cleaning + parsing to both startTime and endTime
    for col in ["startTime", "endTime"]:
        annot_df[col] = annot_df[col].astype(str).str.slice(0, 19)
        annot_df[col] = pd.to_datetime(
            annot_df[col],
            format=time_format,
        )

    # Apply DST correction.
    dst_periods = [
        (pd.Timestamp("2014-03-30"), pd.Timestamp("2014-10-26")),
        (pd.Timestamp("2015-03-29"), pd.Timestamp("2015-10-25")),
        (pd.Timestamp("2016-03-27"), pd.Timestamp("2016-10-30")),
    ]

    def add_one_hour_if_in_dst(ts):
        for start, end in dst_periods:
            if start <= ts < end:
                return ts + pd.Timedelta(hours=1)
        return ts

    annot_df["startTime"] = annot_df["startTime"].apply(add_one_hour_if_in_dst)
    annot_df["endTime"] = annot_df["endTime"].apply(add_one_hour_if_in_dst)

    # create ID column
    annot_df["id"] = int(filepath.split("/")[-1][1:4])  # e.g. P<id>-outdoor.csv

    # add who annotated it
    annot_df["annotator"] = annotator

    # Sort by ID and startTime
    annot_df = annot_df.sort_values(["id", "startTime"])

    return annot_df[["id", "startTime", "endTime", "annotation", "annotator"]]


if __name__ == "__main__":
    main()
