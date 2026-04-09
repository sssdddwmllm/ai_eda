from __future__ import annotations
import pandas as pd
from config.settings import (
    CATEGORICAL_UNIQUE_THRESHOLD,
    ID_UNIQUE_RATIO_THRESHOLD,
)


def _can_parse_datetime(series: pd.Series) -> bool:
    non_null = series.dropna()
    if len(non_null) == 0:
        return False

    sample_size = min(len(non_null), 50)
    sample = non_null.sample(sample_size, random_state=42) if len(non_null) > sample_size else non_null
    converted = pd.to_datetime(sample, errors="coerce")
    return converted.notna().mean() >= 0.8


def infer_schema(df: pd.DataFrame) -> dict:
    schema = {
        "numeric_cols": [],
        "categorical_cols": [],
        "datetime_cols": [],
        "boolean_cols": [],
        "text_cols": [],
        "id_like_cols": [],
    }

    n_rows = max(len(df), 1)

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        nunique = non_null.nunique()
        unique_ratio = nunique / n_rows if n_rows else 0

        if pd.api.types.is_bool_dtype(series):
            schema["boolean_cols"].append(col)
            continue

        if pd.api.types.is_numeric_dtype(series):
            # 唯一值接近总行数，通常更像 id
            if unique_ratio >= ID_UNIQUE_RATIO_THRESHOLD:
                schema["id_like_cols"].append(col)
            else:
                schema["numeric_cols"].append(col)
            continue

        if _can_parse_datetime(series):
            schema["datetime_cols"].append(col)
            continue

        avg_len = non_null.astype(str).map(len).mean() if len(non_null) > 0 else 0

        if unique_ratio >= ID_UNIQUE_RATIO_THRESHOLD and avg_len < 60:
            schema["id_like_cols"].append(col)
        elif nunique <= CATEGORICAL_UNIQUE_THRESHOLD:
            schema["categorical_cols"].append(col)
        elif avg_len >= 40:
            schema["text_cols"].append(col)
        else:
            schema["categorical_cols"].append(col)

    return schema
