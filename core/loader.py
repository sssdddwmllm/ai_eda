from __future__ import annotations
import pandas as pd


def load_file(uploaded_file) -> pd.DataFrame:
    """读取 CSV / Excel 文件。"""
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):
        try:
            df = pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            try:
                df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding="gbk")
    elif file_name.endswith(".xlsx") or file_name.endswith(".xls"):
        df = pd.read_excel(uploaded_file)
    else:
        raise ValueError("仅支持 CSV、XLSX、XLS 文件。")

    return df


def build_meta(df: pd.DataFrame, file_name: str) -> dict:
    memory_usage_mb = round(df.memory_usage(deep=True).sum() / 1024 / 1024, 4)
    return {
        "file_name": file_name,
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "memory_usage_mb": memory_usage_mb,
    }