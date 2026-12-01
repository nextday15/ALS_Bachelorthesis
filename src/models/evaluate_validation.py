"""Fit the latest hyperparameters once on the 219 and score the official validation set.

ANOVA F>=4 and Pearson |r|>0.9 are fit on the training subjects only, then
applied to the validation subjects. There is no cross-validation.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.data_loader import load_task_labels
from src.evaluation.metrics import CLASSES, classification_scores, confusion
from src.features.build_matrices import build_egemaps_ddk_vsa_split
from src.models.pipelines import RANDOM_STATE, build_pipelines
from src.models.seed_stability import PARAM_OVERRIDES
from src.models.train_baseline import (
    ANOVA_F,
    CORR_RANK,
    CORR_THRESHOLD,
    N_SUBJECTS,
    USE_CORR_FILTER,
    _feature_cols,
    _fit_predict,
    _xy,
    load_matrix,
)
from src.utils.logger import TABLE_DIR, ensure_output_dirs, logger

VAL_SPLIT = "val"
OUT_DIR = TABLE_DIR / "validation"
PREFIX = "validation"


def _align(df: pd.DataFrame, columns: list[str], ids: pd.Series) -> pd.DataFrame:
    feature_cols = [c for c in columns if c != "ID"]
    aligned = df.set_index("ID").loc[list(ids), feature_cols].reset_index()
    aligned = aligned[columns]
    if aligned["ID"].tolist() != list(ids):
        raise RuntimeError("ID alignment failed")
    return aligned


def _load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_saved = load_matrix("fused_egemaps_ddk_vsa_train")
    if len(train_saved) != N_SUBJECTS or (train_saved["baseline_split"] != "train").any():
        raise RuntimeError("training matrix is not the 219 training subjects")
    columns = list(train_saved.columns)
    train_ids = train_saved["ID"]
    rebuilt = _align(build_egemaps_ddk_vsa_split("train"), columns, train_ids)
    feat_cols = _feature_cols(train_saved)
    if not np.allclose(
        rebuilt[feat_cols].to_numpy(dtype=float),
        train_saved[feat_cols].to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise RuntimeError("rebuilt training matrix does not match the saved matrix")

    labels = load_task_labels(1, "train")
    official_val = set(labels.loc[labels["baseline_split"] == VAL_SPLIT, "ID"])
    val = build_egemaps_ddk_vsa_split(VAL_SPLIT)
    if set(val["ID"]) != official_val:
        raise RuntimeError("validation IDs do not match the official validation baseline")
    if set(val["ID"]) & set(train_ids):
        raise RuntimeError("validation IDs overlap the training subjects")
    if (val["baseline_split"] != VAL_SPLIT).any():
        raise RuntimeError("training rows leaked into the validation matrix")
    if not set(val["Class"].astype(int)).issubset(set(CLASSES)):
        raise RuntimeError("validation labels are outside classes 1-5")
    val = val[columns]
    return train_saved, val


def _templates():
    base = build_pipelines(
        random_state=RANDOM_STATE,
        anova_f=ANOVA_F,
        use_corr_filter=USE_CORR_FILTER,
        corr_threshold=CORR_THRESHOLD,
        corr_rank=CORR_RANK,
        tuned=True,
    )
    return {
        name: clone(pipe).set_params(**PARAM_OVERRIDES[name])
        for name, pipe in base.items()
    }


def run_validation(train_df: pd.DataFrame, val_df: pd.DataFrame):
    feat_cols = _feature_cols(train_df)
    X_train, y_train = _xy(train_df, feat_cols)
    X_val, y_val = _xy(val_df, feat_cols)
    metric_rows = []
    pred_rows = []
    cm_rows = []
    for name, template in _templates().items():
        y_pred, n_kept = _fit_predict(clone(template), name, X_train, y_train, X_val)
        scores = classification_scores(y_val, y_pred)
        metric_rows.append(
            {
                "model": name,
                "n_train": len(train_df),
                "n_val": len(val_df),
                "n_features": n_kept,
                **scores,
            }
        )
        logger.info(
            "%s macro_f1=%.3f acc=%.3f recall=%.3f mae=%.3f n_feat=%s",
            name,
            scores["macro_f1"],
            scores["accuracy"],
            scores["macro_recall"],
            scores["mae"],
            n_kept,
        )
        cm = confusion(y_val, y_pred)
        for i, true_c in enumerate(CLASSES):
            row = {"model": name, "true_class": true_c}
            for j, pred_c in enumerate(CLASSES):
                row[f"pred_{pred_c}"] = int(cm[i, j])
            cm_rows.append(row)
        for speaker_id, true, pred in zip(val_df["ID"], y_val, y_pred):
            pred_rows.append(
                {
                    "model": name,
                    "ID": speaker_id,
                    "y_true": int(true),
                    "y_pred": int(pred),
                }
            )
    return pd.DataFrame(metric_rows), pd.DataFrame(cm_rows), pd.DataFrame(pred_rows)


def save_validation(metrics, cm_df, pred_df):
    ensure_output_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "metrics": OUT_DIR / f"{PREFIX}_metrics.csv",
        "confusion": OUT_DIR / f"{PREFIX}_confusion.csv",
        "predictions": OUT_DIR / f"{PREFIX}_predictions.csv",
    }
    metrics.to_csv(paths["metrics"], index=False)
    cm_df.to_csv(paths["confusion"], index=False)
    pred_df.to_csv(paths["predictions"], index=False)
    for path in paths.values():
        logger.info("Saved %s", path)


if __name__ == "__main__":
    train_df, val_df = _load_splits()
    logger.info("Validation subjects: %s", len(val_df))
    logger.info(
        "Validation class counts: %s",
        val_df["Class"].value_counts().sort_index().to_dict(),
    )
    metrics, cm_df, pred_df = run_validation(train_df, val_df)
    save_validation(metrics, cm_df, pred_df)
