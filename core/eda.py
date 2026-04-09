from __future__ import annotations
import pandas as pd


def summarize_numeric(df: pd.DataFrame, numeric_cols: list[str]) -> dict:
    result = {}
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) == 0:
            continue

        result[col] = {
            "count": int(series.count()),
            "mean": round(float(series.mean()), 4),
            "median": round(float(series.median()), 4),
            "std": round(float(series.std()), 4) if series.count() > 1 else 0.0,
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "q1": round(float(series.quantile(0.25)), 4),
            "q3": round(float(series.quantile(0.75)), 4),
            "missing_ratio": round(float(df[col].isna().mean()), 4),
        }
    return result


def summarize_categorical(df: pd.DataFrame, categorical_cols: list[str], top_n: int = 10) -> dict:
    result = {}
    for col in categorical_cols:
        vc = (
            df[col]
            .fillna("Missing")
            .astype(str)
            .value_counts(dropna=False)
            .head(top_n)
        )
        result[col] = {
            "unique_count": int(df[col].nunique(dropna=True)),
            "top_values": vc.to_dict(),
            "missing_ratio": round(float(df[col].isna().mean()), 4),
        }
    return result


def summarize_datetime(df: pd.DataFrame, datetime_cols: list[str]) -> dict:
    result = {}
    for col in datetime_cols:
        converted = pd.to_datetime(df[col], errors="coerce")
        valid = converted.dropna()
        if len(valid) == 0:
            continue

        monthly = (
            valid.dt.to_period("M")
            .astype(str)
            .value_counts()
            .sort_index()
            .to_dict()
        )

        result[col] = {
            "min_date": str(valid.min()),
            "max_date": str(valid.max()),
            "monthly_count": monthly,
        }
    return result


def summarize_correlation(df: pd.DataFrame, numeric_cols: list[str]) -> dict:
    if len(numeric_cols) < 2:
        return {}

    corr_df = df[numeric_cols].corr(numeric_only=True).round(4)
    return corr_df.to_dict()


def build_eda_result(
    meta: dict,
    schema: dict,
    quality: dict,
    numeric_summary: dict,
    categorical_summary: dict,
    datetime_summary: dict,
    correlation_summary: dict,
) -> dict:
    return {
        "meta": meta,
        "schema": schema,
        "quality": quality,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "datetime_summary": datetime_summary,
        "correlation_summary": correlation_summary,
    }