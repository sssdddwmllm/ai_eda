from __future__ import annotations
import pandas as pd
import plotly.express as px


def plot_histogram(df: pd.DataFrame, col: str):
    return px.histogram(df, x=col, title=f"{col} 分布", marginal="box")


def plot_box(df: pd.DataFrame, col: str):
    return px.box(df, y=col, title=f"{col} 箱线图")


def plot_bar(df: pd.DataFrame, col: str, top_n: int = 10):
    value_counts = (
        df[col]
        .fillna("Missing")
        .astype(str)
        .value_counts()
        .head(top_n)
        .reset_index()
    )
    value_counts.columns = [col, "count"]
    return px.bar(value_counts, x=col, y="count", title=f"{col} 类别分布")


def plot_time_series(df: pd.DataFrame, col: str):
    dt = pd.to_datetime(df[col], errors="coerce")
    temp = (
        dt.dropna()
        .dt.to_period("M")
        .astype(str)
        .value_counts()
        .sort_index()
        .reset_index()
    )
    temp.columns = ["period", "count"]
    return px.line(temp, x="period", y="count", title=f"{col} 月度趋势")


def plot_corr_heatmap(df: pd.DataFrame, numeric_cols: list[str]):
    corr = df[numeric_cols].corr(numeric_only=True)
    return px.imshow(corr, text_auto=True, aspect="auto", title="数值字段相关性热力图")


def get_column_role(col: str, schema: dict) -> str:
    if col in schema.get("numeric_cols", []):
        return "numeric"
    if col in schema.get("categorical_cols", []):
        return "categorical"
    if col in schema.get("datetime_cols", []):
        return "datetime"
    if col in schema.get("boolean_cols", []):
        return "boolean"
    if col in schema.get("text_cols", []):
        return "text"
    if col in schema.get("id_like_cols", []):
        return "id_like"
    return "unknown"


def get_available_chart_types(x_col: str, y_col: str | None, schema: dict) -> list[str]:
    """
    根据 X/Y 字段组合返回可用图表类型
    """
    x_role = get_column_role(x_col, schema)
    y_role = get_column_role(y_col, schema) if y_col else None

    if not y_col:
        if x_role == "numeric":
            return ["直方图", "箱线图"]
        if x_role in ["categorical", "boolean", "text"]:
            return ["柱状图", "饼图"]
        if x_role == "datetime":
            return ["时间趋势图"]
        return []

    # 两个字段
    if x_role == "numeric" and y_role == "numeric":
        return ["散点图", "折线图"]

    if x_role in ["categorical", "boolean", "text"] and y_role == "numeric":
        return ["分组柱状图", "箱线图"]

    if x_role == "datetime" and y_role == "numeric":
        return ["折线图", "散点图"]

    if x_role in ["categorical", "boolean", "text"] and y_role in ["categorical", "boolean", "text"]:
        return ["交叉柱状图"]

    return []


def plot_custom_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str | None,
    chart_type: str
):
    """
    按用户选择生成图表
    """
    if chart_type == "直方图":
        return px.histogram(df, x=x_col, title=f"{x_col} 直方图")

    if chart_type == "箱线图" and y_col is None:
        return px.box(df, y=x_col, title=f"{x_col} 箱线图")

    if chart_type == "柱状图":
        temp = (
            df[x_col]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .reset_index()
        )
        temp.columns = [x_col, "count"]
        return px.bar(temp, x=x_col, y="count", title=f"{x_col} 柱状图")

    if chart_type == "饼图":
        temp = (
            df[x_col]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .reset_index()
        )
        temp.columns = [x_col, "count"]
        return px.pie(temp, names=x_col, values="count", title=f"{x_col} 饼图")

    if chart_type == "时间趋势图":
        dt = pd.to_datetime(df[x_col], errors="coerce")
        temp = (
            dt.dropna()
            .dt.to_period("M")
            .astype(str)
            .value_counts()
            .sort_index()
            .reset_index()
        )
        temp.columns = [x_col, "count"]
        return px.line(temp, x=x_col, y="count", title=f"{x_col} 时间趋势图")

    if chart_type == "散点图":
        return px.scatter(df, x=x_col, y=y_col, title=f"{x_col} vs {y_col} 散点图")

    if chart_type == "折线图":
        return px.line(df, x=x_col, y=y_col, title=f"{x_col} vs {y_col} 折线图")

    if chart_type == "分组柱状图":
        temp = (
            df.groupby(x_col, dropna=False)[y_col]
            .mean()
            .reset_index()
        )
        return px.bar(temp, x=x_col, y=y_col, title=f"{x_col} 分组下 {y_col} 的均值柱状图")

    if chart_type == "箱线图" and y_col is not None:
        return px.box(df, x=x_col, y=y_col, title=f"{x_col} 分组下 {y_col} 箱线图")

    if chart_type == "交叉柱状图":
        temp = (
            df.groupby([x_col, y_col], dropna=False)
            .size()
            .reset_index(name="count")
        )
        return px.bar(temp, x=x_col, y="count", color=y_col, barmode="group", title=f"{x_col} 与 {y_col} 交叉柱状图")

    raise ValueError("当前图表类型不支持，请重新选择。")