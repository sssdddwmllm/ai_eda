from __future__ import annotations
import numpy as np
import pandas as pd


def apply_missing_strategies(
    df: pd.DataFrame,
    schema: dict,
    strategies: dict[str, str]
) -> tuple[pd.DataFrame, dict]:
    """
    strategies 示例：
    {
        "Age": "median",
        "Cabin": "missing",
        "Embarked": "mode",
        "Fare": "drop_row",
        "Ticket": "drop_column"
    }
    """
    df_clean = df.copy()
    logs = {
        "column_methods": {},
        "drop_row_summary": None,
        "drop_column_summary": None
    }

    drop_row_cols = []
    drop_columns = []

    numeric_cols = set(schema.get("numeric_cols", []))
    categorical_cols = set(schema.get("categorical_cols", []))
    datetime_cols = set(schema.get("datetime_cols", []))
    boolean_cols = set(schema.get("boolean_cols", []))
    text_cols = set(schema.get("text_cols", []))
    id_like_cols = set(schema.get("id_like_cols", []))

    for col, method in strategies.items():
        if col not in df_clean.columns:
            continue

        missing_count = int(df_clean[col].isna().sum())
        if missing_count == 0 or method == "skip":
            continue

        if method == "drop_column":
            drop_columns.append(col)
            logs["column_methods"][col] = {
                "method": "drop_column",
                "missing_count_before": missing_count
            }
            continue

        if method == "drop_row":
            drop_row_cols.append(col)
            logs["column_methods"][col] = {
                "method": "drop_row",
                "missing_count_before": missing_count
            }
            continue

        if col in numeric_cols:
            if method == "mean":
                fill_value = df_clean[col].mean()
            elif method == "median":
                fill_value = df_clean[col].median()
            elif method == "zero":
                fill_value = 0
            else:
                continue

            df_clean[col] = df_clean[col].fillna(fill_value)
            logs["column_methods"][col] = {
                "method": method,
                "missing_count_before": missing_count,
                "fill_value": float(fill_value) if pd.notna(fill_value) else None
            }

        elif col in datetime_cols:
            dt_series = pd.to_datetime(df_clean[col], errors="coerce")

            if method == "ffill":
                dt_series = dt_series.ffill()
            elif method == "bfill":
                dt_series = dt_series.bfill()
            else:
                continue

            df_clean[col] = dt_series
            logs["column_methods"][col] = {
                "method": method,
                "missing_count_before": missing_count,
                "fill_value": None
            }

        elif col in boolean_cols:
            if method == "mode":
                mode_series = df_clean[col].mode(dropna=True)
                if mode_series.empty:
                    continue
                fill_value = mode_series.iloc[0]
            else:
                continue

            df_clean[col] = df_clean[col].fillna(fill_value)
            logs["column_methods"][col] = {
                "method": method,
                "missing_count_before": missing_count,
                "fill_value": bool(fill_value) if pd.notna(fill_value) else None
            }

        elif col in categorical_cols or col in text_cols or col in id_like_cols:
            if method == "mode":
                mode_series = df_clean[col].mode(dropna=True)
                fill_value = mode_series.iloc[0] if not mode_series.empty else "Missing"
            elif method == "missing":
                fill_value = "Missing"
            else:
                continue

            df_clean[col] = df_clean[col].fillna(fill_value)
            logs["column_methods"][col] = {
                "method": method,
                "missing_count_before": missing_count,
                "fill_value": str(fill_value)
            }

    if drop_columns:
        existing_drop_columns = [col for col in drop_columns if col in df_clean.columns]
        before_cols = len(df_clean.columns)
        df_clean = df_clean.drop(columns=existing_drop_columns)
        after_cols = len(df_clean.columns)

        logs["drop_column_summary"] = {
            "columns": existing_drop_columns,
            "columns_removed": before_cols - after_cols,
            "columns_before": before_cols,
            "columns_after": after_cols
        }

    if drop_row_cols:
        valid_drop_row_cols = [col for col in drop_row_cols if col in df_clean.columns]
        before_rows = len(df_clean)
        df_clean = df_clean.dropna(subset=valid_drop_row_cols)
        after_rows = len(df_clean)

        logs["drop_row_summary"] = {
            "columns": valid_drop_row_cols,
            "rows_removed": before_rows - after_rows,
            "rows_before": before_rows,
            "rows_after": after_rows
        }

    return df_clean, logs


def apply_outlier_strategies(
    df: pd.DataFrame,
    numeric_cols: list[str],
    strategies: dict[str, str]
) -> tuple[pd.DataFrame, dict]:
    """
    strategies 示例：
    {
        "Age": "iqr_cap",
        "Fare": "drop_row",
        "Balance": "drop_column",
        "Salary": "skip"
    }
    """
    df_clean = df.copy()
    logs = {
        "column_methods": {},
        "drop_row_summary": None,
        "drop_column_summary": None
    }

    drop_row_masks = []
    drop_columns = []

    for col in numeric_cols:
        if col not in df_clean.columns:
            continue

        method = strategies.get(col, "skip")
        if method == "skip":
            continue

        series = df_clean[col].dropna()
        if len(series) < 5:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df_clean[col] < lower) | (df_clean[col] > upper)
        outlier_count = int(mask.sum())

        if outlier_count == 0:
            continue

        if method == "drop_column":
            drop_columns.append(col)
            logs["column_methods"][col] = {
                "method": "drop_column",
                "outlier_count_before": outlier_count,
                "lower_bound": round(float(lower), 4),
                "upper_bound": round(float(upper), 4)
            }
            continue

        if method == "drop_row":
            drop_row_masks.append(mask)
            logs["column_methods"][col] = {
                "method": "drop_row",
                "outlier_count_before": outlier_count,
                "lower_bound": round(float(lower), 4),
                "upper_bound": round(float(upper), 4)
            }
            continue

        if method == "iqr_cap":
            df_clean[col] = np.where(df_clean[col] < lower, lower, df_clean[col])
            df_clean[col] = np.where(df_clean[col] > upper, upper, df_clean[col])

            new_mask = (df_clean[col] < lower) | (df_clean[col] > upper)
            logs["column_methods"][col] = {
                "method": "iqr_cap",
                "outlier_count_before": outlier_count,
                "outlier_count_after": int(new_mask.sum()),
                "lower_bound": round(float(lower), 4),
                "upper_bound": round(float(upper), 4)
            }

    if drop_columns:
        existing_drop_columns = [col for col in drop_columns if col in df_clean.columns]
        before_cols = len(df_clean.columns)
        df_clean = df_clean.drop(columns=existing_drop_columns)
        after_cols = len(df_clean.columns)

        logs["drop_column_summary"] = {
            "columns": existing_drop_columns,
            "columns_removed": before_cols - after_cols,
            "columns_before": before_cols,
            "columns_after": after_cols
        }

    if drop_row_masks:
        combined_mask = drop_row_masks[0].copy()
        for m in drop_row_masks[1:]:
            combined_mask = combined_mask | m

        before_rows = len(df_clean)
        df_clean = df_clean.loc[~combined_mask].copy()
        after_rows = len(df_clean)

        drop_row_cols = [
            col for col, info in logs["column_methods"].items()
            if info["method"] == "drop_row"
        ]

        logs["drop_row_summary"] = {
            "columns": drop_row_cols,
            "rows_removed": before_rows - after_rows,
            "rows_before": before_rows,
            "rows_after": after_rows
        }

    return df_clean, logs


def remove_duplicate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before_rows = len(df)
    duplicate_count = int(df.duplicated().sum())
    df_clean = df.drop_duplicates().copy()
    after_rows = len(df_clean)

    logs = {
        "duplicates_found": duplicate_count,
        "rows_before": before_rows,
        "rows_after": after_rows,
        "rows_removed": before_rows - after_rows
    }
    return df_clean, logs