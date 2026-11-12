from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
HF_CACHE_DIR = PROJECT_ROOT.parent / "hf_cache"  # Cache for HuggingFace models
CACHE_DIR = PROJECT_ROOT.parent / "cache"  # Cache for other models

# Annotation files
#   Capture24
ANOT_DIR = PROJECT_ROOT / "annotations"
C24 = "CAPTURE24"
C24_MAN_ANNOT_PATH_FMT = str(ANOT_DIR / "c24_manual_annotations/P*.csv")
C24_MAN_ANNOT_PKL = ANOT_DIR / "c24_manual_annotations.pkl"
C24_BLIP_ANNOT_PKL = ANOT_DIR / "c24_blip2_annotations.pkl"
C24_MERGE_ANNOT_PKL = ANOT_DIR / "c24_merged_annotations.pkl"
C24_INT_JSON = ANOT_DIR / "c24_intensity_dict.json"
C24_COMP_CSV = ANOT_DIR / "c24_compendium_labels.csv"

#   ELSA
ELSA = "ELSA"
ELSA_MAN_ANNOT_PATH_FMT = str(ANOT_DIR / "elsa_manual_annotations/*/Outdoor.csv")
ELSA_MAN_ANNOT_PKL = ANOT_DIR / "elsa_manual_annotations.pkl"
ELSA_BLIP_ANNOT_PKL = ANOT_DIR / "elsa_blip2_annotations.pkl"
ELSA_BLIP_CAR_PKL = ANOT_DIR / "elsa_Question_Was_this_im.pkl"
ELSA_MERGE_ANNOT_PKL = ANOT_DIR / "elsa_merged_annotations.pkl"

SSL_WINDOW_SECS = [5, 10, 30]
UNDEFINED = "undefined"
UNDEFINED_LABELS = [UNDEFINED, "uncodeable"]
INDOOR = "indoor"
OUTDOOR = "outdoor"
DEFINED_OUTDOOR_LABELS = [INDOOR, OUTDOOR]
UNIQ_OUTDOOR_LABELS = DEFINED_OUTDOOR_LABELS + UNDEFINED_LABELS
UNIQ_INTENSITY_LABELS = ["sleep", "sedentary", "light", "MVPA", "undefined"]
MANUAL = "manual"
VLM = "vlm"

# Metric names
TRAIN_LOSS = "train/loss"
VAL_LOSS = "val/loss"

# Column names
ID = "id"
START_TIME = "start_time"
TIME = "time"
CART_TIME = "cartesian_time"
CART_TIMES = ["time_year_cos", "time_year_sin", "time_day_cos", "time_day_sin"]
LIGHT = "light"
LOG1LIGHT = "log1_light"
NORMLOG1LIGHT = "norm_log1_light"
TEMP = "temperature"
NORMTEMP = "norm_temp"
ACC_X = "x"
ACC_Y = "y"
ACC_Z = "z"
ACC_FEATS = "acc_feats"
ACC_EMBEDS = "accel_embeds"


FEAT_NAMES = [
    CART_TIME,
    LIGHT,
    LOG1LIGHT,
    NORMLOG1LIGHT,
    TEMP,
    NORMTEMP,
    ACC_X,
    ACC_Y,
    ACC_Z,
    ACC_FEATS,
    ACC_EMBEDS,
]

OUT_LAB = "outdoor_label"
PRED_OUT_LAB = "predicted_outdoor_label"
INTENSE_LAB = "intensity_label"
MASK = "mask"
CFG_HASH = "config_hash"

# Files that are not publicly available
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

# capture24
C24_CWA_DIR = DATA_DIR / "c24_cwa"
C24_IMG_PKL = DATA_DIR / "c24_wearable_camera.pkl"

# elsa
ELSA_CWA_DIR = DATA_DIR / "elsa_cwa"
ELSA_IMG_PKL = DATA_DIR / "elsa_wearable_camera.pkl"

CFG_JSON = "config.json"
C24_DEV_PKL = "dev.pkl"
C24_TEST_PKL = "test.pkl"

# Configs
CFG_DIR = PROJECT_ROOT / "configs"
DATA_CFG_DIR = CFG_DIR / "data"
SWEEP_CFG_DIR = CFG_DIR / "sweep"
EXCLUDE_KEYS = ["save", "overwrite", "num_workers", "device", "batch_size"]

# Outputs
OUT_DIR = PROJECT_ROOT / "outputs"  # used to save ran configs
RESULT_DIR = PROJECT_ROOT / "results"  # used to save results from runs
PREDICT_DIR = PROJECT_ROOT / "predict"  # used to save final model results
SCALING_DIR = PROJECT_ROOT / "scaling"  # results from scaling experiment
SCAL_INIT_DIR = PROJECT_ROOT / "scaling_init"  # results from initial scaling experiment
FIGURE_DIR = PROJECT_ROOT / "figures"  # used to save figures
HPARAMS_JSON = "hparams.json"
PART_METRICS_CSV = "participant_metrics.csv"
PRED_METRICS_CSV = "prediction_metrics.csv"
PREDS_PKL = "predictions.pkl"
