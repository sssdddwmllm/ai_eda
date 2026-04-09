from __future__ import annotations
import json
import pandas as pd
import streamlit as st

from config.settings import APP_TITLE, APP_ICON, MAX_PREVIEW_ROWS, MAX_CHART_COLUMNS
from core.loader import load_file, build_meta
from core.schema import infer_schema
from core.quality import analyze_quality
from core.eda import (
    summarize_numeric,
    summarize_categorical,
    summarize_datetime,
    summarize_correlation,
    build_eda_result,
)
from core.visualize import (
    plot_histogram,
    plot_box,
    plot_bar,
    plot_time_series,
    plot_corr_heatmap,
    get_available_chart_types,
    plot_custom_chart,
)
from core.llm import generate_ai_summary
from core.report import build_markdown_report
from core.preprocess import (
    apply_missing_strategies,
    apply_outlier_strategies,
    remove_duplicate_rows,
)
from config.settings import LLM_PROVIDER, DEEPSEEK_API_KEY, DEEPSEEK_MODEL

st.write("当前LLM_PROVIDER:", LLM_PROVIDER)
st.write("DeepSeek模型:", DEEPSEEK_MODEL)
st.write("DeepSeek Key 是否读取到:", bool(DEEPSEEK_API_KEY))



st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide")
st.title(f"{APP_ICON} {APP_TITLE}")
st.caption("上传数据后，系统会自动完成数据质量检查、可选预处理、EDA 分析，并生成可下载报告。")

uploaded_file = st.file_uploader(
    "上传 CSV / Excel 文件",
    type=["csv", "xlsx", "xls"]
)

if "summary_text" not in st.session_state:
    st.session_state.summary_text = ""

if "processed_df" not in st.session_state:
    st.session_state.processed_df = None

if "preprocess_logs" not in st.session_state:
    st.session_state.preprocess_logs = {}

if "last_file_name" not in st.session_state:
    st.session_state.last_file_name = None


def build_all_analysis(df: pd.DataFrame, file_name: str) -> tuple[dict, dict, dict, dict, dict, dict]:
    meta = build_meta(df, file_name)
    schema = infer_schema(df)
    quality = analyze_quality(df)
    numeric_summary = summarize_numeric(df, schema["numeric_cols"])
    categorical_summary = summarize_categorical(df, schema["categorical_cols"])
    datetime_summary = summarize_datetime(df, schema["datetime_cols"])
    correlation_summary = summarize_correlation(df, schema["numeric_cols"])

    eda_result = build_eda_result(
        meta=meta,
        schema=schema,
        quality=quality,
        numeric_summary=numeric_summary,
        categorical_summary=categorical_summary,
        datetime_summary=datetime_summary,
        correlation_summary=correlation_summary,
    )

    return eda_result, meta, schema, quality, numeric_summary, categorical_summary


def get_missing_method_options(col: str, schema: dict) -> dict[str, str]:
    if col in schema["numeric_cols"]:
        return {
            "不处理": "skip",
            "用中位数填补": "median",
            "用均值填补": "mean",
            "用 0 填补": "zero",
            "删除该列缺失所在行": "drop_row",
            "删除整列": "drop_column",
        }

    if col in schema["datetime_cols"]:
        return {
            "不处理": "skip",
            "前向填充（ffill）": "ffill",
            "后向填充（bfill）": "bfill",
            "删除该列缺失所在行": "drop_row",
            "删除整列": "drop_column",
        }

    if col in schema["boolean_cols"]:
        return {
            "不处理": "skip",
            "用众数填补": "mode",
            "删除该列缺失所在行": "drop_row",
            "删除整列": "drop_column",
        }

    return {
        "不处理": "skip",
        "用众数填补": "mode",
        "填充为 Missing": "missing",
        "删除该列缺失所在行": "drop_row",
        "删除整列": "drop_column",
    }


def get_default_missing_option(col: str, schema: dict) -> str:
    if col in schema["numeric_cols"]:
        return "用中位数填补"
    if col in schema["datetime_cols"]:
        return "不处理"
    if col in schema["boolean_cols"]:
        return "用众数填补"
    return "填充为 Missing"

def get_column_type_label(col: str, schema: dict) -> str:
    if col in schema["numeric_cols"]:
        return "数值型"
    if col in schema["categorical_cols"]:
        return "类别型"
    if col in schema["datetime_cols"]:
        return "时间型"
    if col in schema["boolean_cols"]:
        return "布尔型"
    if col in schema["text_cols"]:
        return "文本型"
    if col in schema["id_like_cols"]:
        return "疑似ID型"
    return "未知类型"


def get_outlier_method_options() -> dict[str, str]:
    return {
        "不处理": "skip",
        "IQR 截尾": "iqr_cap",
        "删除异常值所在行": "drop_row",
        "删除整列": "drop_column",
    }


def get_default_outlier_option() -> str:
    return "IQR 截尾"

if uploaded_file:
    try:
        raw_df = load_file(uploaded_file)
    except Exception as e:
        st.error(f"文件读取失败：{e}")
        st.stop()

    # 切换文件时重置状态
    if st.session_state.last_file_name != uploaded_file.name:
        st.session_state.last_file_name = uploaded_file.name
        st.session_state.summary_text = ""
        st.session_state.processed_df = None
        st.session_state.preprocess_logs = {}

    raw_eda_result, raw_meta, raw_schema, raw_quality, _, _ = build_all_analysis(raw_df, uploaded_file.name)

    # 当前用于分析的数据：默认原始数据；执行预处理后切换为处理后数据
    if st.session_state.processed_df is not None:
        active_df = st.session_state.processed_df.copy()
        source_mode = "清洗后数据"
    else:
        active_df = raw_df.copy()
        source_mode = "原始数据"

    eda_result, meta, schema, quality, numeric_summary, categorical_summary = build_all_analysis(active_df, uploaded_file.name)

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
        ["数据预览", "字段识别", "数据质量", "数据预处理", "图表分析", "摘要生成", "结果JSON"]
    )

    with tab1:
        st.subheader("数据概况")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("行数", meta["n_rows"])
        c2.metric("列数", meta["n_cols"])
        c3.metric("内存(MB)", meta["memory_usage_mb"])
        c4.metric("重复记录", quality["duplicate_count"])

        st.info(f"当前分析基于：{source_mode}")

        st.subheader("前几行数据")
        st.dataframe(active_df.head(MAX_PREVIEW_ROWS), width="stretch")

        st.subheader("字段类型")
        dtype_df = pd.DataFrame({
            "字段名": active_df.columns,
            "数据类型": [str(x) for x in active_df.dtypes]
        })
        st.dataframe(dtype_df, width="stretch")

    with tab2:
        st.subheader("字段识别结果")

        schema_name_map = {
            "numeric_cols": "数值字段",
            "categorical_cols": "类别字段",
            "datetime_cols": "时间字段",
            "boolean_cols": "布尔字段",
            "text_cols": "文本字段",
            "id_like_cols": "疑似ID字段",
        }

        for key, cols in schema.items():
            display_name = schema_name_map.get(key, key)
            st.markdown(f"### {display_name}")
            if cols:
                for col in cols:
                    st.write(f"- {col}")
            else:
                st.write("无")

    with tab3:
        st.subheader("数据质量检查")
        st.info(f"当前质量检查基于：{source_mode}")

        st.markdown("### 缺失值分析")
        missing_df = pd.DataFrame({
            "字段名": list(quality["missing_ratio_by_col"].keys()),
            "缺失率": list(quality["missing_ratio_by_col"].values())
        }).sort_values("缺失率", ascending=False)
        st.dataframe(missing_df, width="stretch")

        st.markdown("### 异常值比例（数值字段）")
        if quality["outlier_ratio_by_col"]:
            outlier_df = pd.DataFrame({
                "字段名": list(quality["outlier_ratio_by_col"].keys()),
                "异常值比例": list(quality["outlier_ratio_by_col"].values())
            }).sort_values("异常值比例", ascending=False)
            st.dataframe(outlier_df, width="stretch")
        else:
            st.info("当前数据没有可分析的数值字段。")

        st.markdown("### 额外提醒")
        st.write(f"高缺失字段：{quality['high_missing_cols'] if quality['high_missing_cols'] else '无'}")
        st.write(f"常量字段：{quality['constant_cols'] if quality['constant_cols'] else '无'}")

        if st.session_state.processed_df is not None:
            st.markdown("### 清洗前后对比")
            compare_col1, compare_col2, compare_col3 = st.columns(3)
            raw_missing_total = int(raw_df.isna().sum().sum())
            active_missing_total = int(active_df.isna().sum().sum())

            def count_total_outliers(df_input: pd.DataFrame) -> int:
                q = analyze_quality(df_input)
                total = 0
                for col, ratio in q["outlier_ratio_by_col"].items():
                    if col in df_input.columns:
                        total += int(round(ratio * df_input[col].dropna().shape[0]))
                return total

            raw_outlier_total = count_total_outliers(raw_df)
            active_outlier_total = count_total_outliers(active_df)

            compare_col1.metric("总缺失值（原始）", raw_missing_total)
            compare_col2.metric("总缺失值（当前）", active_missing_total, delta=active_missing_total - raw_missing_total)
            compare_col3.metric("估计异常值数量变化", active_outlier_total - raw_outlier_total)

    with tab4:
        st.subheader("数据预处理")
        st.caption("建议先查看数据质量，再选择是否执行预处理。")
    
        st.markdown("### 重复值处理")
        do_duplicate = st.checkbox("删除重复行", value=False)
        raw_duplicate_count = int(raw_df.duplicated().sum())
        st.write(f"原始数据中的重复行数：{raw_duplicate_count}")
    
        st.markdown("### 缺失值处理")
        do_missing = st.checkbox("启用缺失值处理", value=False)
        missing_strategy_map = {}
    
        if do_missing:
            raw_missing_cols = [
                col for col, ratio in raw_quality["missing_ratio_by_col"].items()
                if ratio > 0
            ]
    
            if raw_missing_cols:
                st.info("下面只显示存在缺失值的列，请为每一列单独选择处理方式。")
    
                for col in raw_missing_cols:
                    col_type = get_column_type_label(col, raw_schema)
                    options_map = get_missing_method_options(col, raw_schema)
                    option_labels = list(options_map.keys())
                    default_label = get_default_missing_option(col, raw_schema)
                    default_index = option_labels.index(default_label) if default_label in option_labels else 0
    
                    selected_label = st.selectbox(
                        f"{col} | 类型：{col_type} | 缺失率：{raw_quality['missing_ratio_by_col'][col]:.2%}",
                        options=option_labels,
                        index=default_index,
                        key=f"missing_strategy_{col}"
                    )
                    missing_strategy_map[col] = options_map[selected_label]
            else:
                st.success("当前数据没有缺失值，无需处理。")
    
        st.markdown("### 异常值处理")
        do_outlier = st.checkbox("启用异常值处理", value=False)
        outlier_strategy_map = {}
    
        if do_outlier:
            raw_outlier_cols = [
                col for col, ratio in raw_quality["outlier_ratio_by_col"].items()
                if ratio > 0
            ]
    
            if raw_outlier_cols:
                st.info("下面只显示识别到异常值的数值列，请为每一列单独选择处理方式。")
    
                outlier_options_map = get_outlier_method_options()
                outlier_option_labels = list(outlier_options_map.keys())
                default_label = get_default_outlier_option()
                default_index = outlier_option_labels.index(default_label)
    
                for col in raw_outlier_cols:
                    selected_label = st.selectbox(
                        f"{col} | 类型：数值型 | 异常值比例：{raw_quality['outlier_ratio_by_col'][col]:.2%}",
                        options=outlier_option_labels,
                        index=default_index,
                        key=f"outlier_strategy_{col}"
                    )
                    outlier_strategy_map[col] = outlier_options_map[selected_label]
            else:
                st.success("当前数据未识别到异常值，无需处理。")
    
        col_a, col_b = st.columns(2)
    
        with col_a:
            if st.button("执行预处理", type="primary"):
                processed_df = raw_df.copy()
                preprocess_logs = {}
    
                process_schema = infer_schema(processed_df)
    
                if do_duplicate:
                    processed_df, duplicate_logs = remove_duplicate_rows(processed_df)
                    preprocess_logs["duplicate"] = duplicate_logs
    
                if do_missing and missing_strategy_map:
                    process_schema = infer_schema(processed_df)
                    processed_df, missing_summary = apply_missing_strategies(
                        processed_df,
                        process_schema,
                        missing_strategy_map
                    )
                    preprocess_logs["missing"] = missing_summary
    
                if do_outlier and outlier_strategy_map:
                    process_schema = infer_schema(processed_df)
                    processed_df, outlier_summary = apply_outlier_strategies(
                        processed_df,
                        process_schema["numeric_cols"],
                        outlier_strategy_map
                    )
                    preprocess_logs["outlier"] = outlier_summary
    
                st.session_state.processed_df = processed_df
                st.session_state.preprocess_logs = preprocess_logs
                st.session_state.summary_text = ""
    
                st.success("预处理完成，后续图表、摘要、报告将基于清洗后数据。")
    
        with col_b:
            if st.button("恢复原始数据"):
                st.session_state.processed_df = None
                st.session_state.preprocess_logs = {}
                st.session_state.summary_text = ""
                st.success("已恢复为原始数据分析模式。")
    
        st.markdown("### 当前预处理日志")
        if st.session_state.preprocess_logs:
            st.json(st.session_state.preprocess_logs)
        else:
            st.info("尚未执行预处理。")
    
        st.markdown("### 清洗前后每列缺失率变化")
        current_missing_df = pd.DataFrame({
            "字段名": list(raw_quality["missing_ratio_by_col"].keys()),
            "清洗前缺失率": list(raw_quality["missing_ratio_by_col"].values())
        })
    
        active_quality_for_compare = analyze_quality(active_df)
        after_missing_map = active_quality_for_compare["missing_ratio_by_col"]
    
        current_missing_df["清洗后缺失率"] = current_missing_df["字段名"].map(after_missing_map)
        current_missing_df["清洗后缺失率"] = current_missing_df["清洗后缺失率"].fillna("列已删除")
    
        def calc_missing_change(row):
            before = row["清洗前缺失率"]
            after = row["清洗后缺失率"]
            if after == "列已删除":
                return "列已删除"
            return round(after - before, 4)
    
        current_missing_df["变化"] = current_missing_df.apply(calc_missing_change, axis=1)
        st.dataframe(current_missing_df, width="stretch")
    
        st.markdown("### 当前用于分析的数据预览")
        st.dataframe(active_df.head(MAX_PREVIEW_ROWS), width="stretch")
    
        if st.session_state.processed_df is not None:
            csv_data = st.session_state.processed_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "下载清洗后数据 CSV",
                data=csv_data,
                file_name="cleaned_data.csv",
                mime="text/csv",
            )
    
    with tab5:
        st.subheader("图表分析")
        st.info(f"当前图表基于：{source_mode}")
    
        chart_mode = st.radio(
            "选择图表模式",
            ["自动推荐图表", "自定义图表"],
            horizontal=True
        )
    
        if chart_mode == "自动推荐图表":
            st.markdown("### 数值字段图表")
            if schema["numeric_cols"]:
                for col in schema["numeric_cols"][:MAX_CHART_COLUMNS]:
                    st.markdown(f"#### {col}")
                    left, right = st.columns(2)
                    with left:
                        st.plotly_chart(plot_histogram(active_df, col), width="stretch")
                    with right:
                        st.plotly_chart(plot_box(active_df, col), width="stretch")
            else:
                st.info("没有可展示的数值字段。")
    
            st.markdown("### 类别字段图表")
            if schema["categorical_cols"]:
                for col in schema["categorical_cols"][:MAX_CHART_COLUMNS]:
                    st.markdown(f"#### {col}")
                    st.plotly_chart(plot_bar(active_df, col), width="stretch")
            else:
                st.info("没有可展示的类别字段。")
    
            st.markdown("### 时间字段趋势")
            if schema["datetime_cols"]:
                for col in schema["datetime_cols"][:2]:
                    st.markdown(f"#### {col}")
                    st.plotly_chart(plot_time_series(active_df, col), width="stretch")
            else:
                st.info("没有识别到时间字段。")
    
            st.markdown("### 相关性热力图")
            if len(schema["numeric_cols"]) >= 2:
                st.plotly_chart(
                    plot_corr_heatmap(active_df, schema["numeric_cols"]),
                    width="stretch"
                )
            else:
                st.info("至少需要 2 个数值字段才能生成相关性热力图。")
    
        else:
            st.markdown("### 自定义图表构建器")
    
            available_columns = list(active_df.columns)
    
            x_col = st.selectbox(
                "选择 X 轴字段",
                options=available_columns,
                index=0 if available_columns else None,
                key="custom_chart_x"
            )
    
            y_options = ["不选择 Y 轴"] + available_columns
            y_selected = st.selectbox(
                "选择 Y 轴字段（可选）",
                options=y_options,
                index=0,
                key="custom_chart_y"
            )
    
            y_col = None if y_selected == "不选择 Y 轴" else y_selected
    
            if y_col == x_col:
                st.warning("X 轴和 Y 轴不能选择同一列，请重新选择。")
            else:
                chart_types = get_available_chart_types(x_col, y_col, schema)
    
                if chart_types:
                    chart_type = st.selectbox(
                        "选择图表类型",
                        options=chart_types,
                        key="custom_chart_type"
                    )
    
                    st.caption("系统会根据你选择的字段类型，自动筛选可用图表类型。")
    
                    if st.button("生成图表", type="primary"):
                        try:
                            fig = plot_custom_chart(active_df, x_col, y_col, chart_type)
                            st.plotly_chart(fig, width="stretch")
                        except Exception as e:
                            st.error(f"图表生成失败：{e}")
                else:
                    st.info("当前选择的字段组合没有可用图表类型，请更换 X/Y 轴。")
      
    with tab6:
        st.subheader("摘要生成")
        st.write("若配置了 OpenAI API Key，则优先生成 AI 摘要；否则自动走规则版摘要。")

        if st.button("生成摘要"):
            with st.spinner("正在生成摘要..."):
                st.session_state.summary_text = generate_ai_summary(eda_result)

        if st.session_state.summary_text:
            st.markdown(st.session_state.summary_text)

            report_md = build_markdown_report(
                eda_result=eda_result,
                summary_text=st.session_state.summary_text,
                preprocess_logs=st.session_state.preprocess_logs,
                source_mode=source_mode
            )

            st.download_button(
                label="下载 Markdown 报告",
                data=report_md,
                file_name="eda_report.md",
                mime="text/markdown",
            )

    with tab7:
        st.subheader("结构化结果 JSON")
        json_result = {
            "source_mode": source_mode,
            "preprocess_logs": st.session_state.preprocess_logs,
            "eda_result": eda_result
        }
        st.code(json.dumps(json_result, ensure_ascii=False, indent=2), language="json")

else:
    st.info("请先上传一个 CSV 或 Excel 文件。")