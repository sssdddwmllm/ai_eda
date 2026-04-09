from __future__ import annotations
import numpy as np
import pandas as pd
from config.settings import HIGH_MISSING_THRESHOLD


def analyze_quality(df: pd.DataFrame) -> dict:
    missing_ratio_by_col = df.isna().mean().round(4).to_dict()
    duplicate_count = int(df.duplicated().sum())

    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
    high_missing_cols = [
        col for col, ratio in missing_ratio_by_col.items()
        if ratio >= HIGH_MISSING_THRESHOLD
    ]

    outlier_ratio_by_col = {}
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 5:
            outlier_ratio_by_col[col] = 0.0
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1

        if iqr == 0:
            outlier_ratio_by_col[col] = 0.0
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        ratio = ((series < lower) | (series > upper)).mean()
        outlier_ratio_by_col[col] = round(float(ratio), 4)

    return {
        "missing_ratio_by_col": missing_ratio_by_col,
        "duplicate_count": duplicate_count,
        "constant_cols": constant_cols,
        "high_missing_cols": high_missing_cols,
        "outlier_ratio_by_col": outlier_ratio_by_col,
    }