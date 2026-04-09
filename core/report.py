from __future__ import annotations


def _format_preprocess_logs(preprocess_logs: dict | None) -> list[str]:
    lines = []
    if not preprocess_logs:
        lines.append("- 未执行预处理。")
        return lines

    duplicate_logs = preprocess_logs.get("duplicate", {})
    missing_logs = preprocess_logs.get("missing", {})
    outlier_logs = preprocess_logs.get("outlier", {})

    if duplicate_logs:
        lines.append("### 重复值处理")
        lines.append(
            f"- 删除重复行：发现重复行 {duplicate_logs['duplicates_found']} 条，"
            f"删除 {duplicate_logs['rows_removed']} 行，"
            f"处理前行数={duplicate_logs['rows_before']}，"
            f"处理后行数={duplicate_logs['rows_after']}"
        )

    if missing_logs:
        lines.append("### 缺失值处理")

        column_methods = missing_logs.get("column_methods", {})
        drop_row_summary = missing_logs.get("drop_row_summary")
        drop_column_summary = missing_logs.get("drop_column_summary")

        if column_methods:
            for col, info in column_methods.items():
                if info["method"] == "drop_row":
                    lines.append(
                        f"- {col}: 方法=删除缺失所在行，处理前缺失数={info['missing_count_before']}"
                    )
                elif info["method"] == "drop_column":
                    lines.append(
                        f"- {col}: 方法=删除整列，处理前缺失数={info['missing_count_before']}"
                    )
                else:
                    lines.append(
                        f"- {col}: 方法={info['method']}，处理前缺失数={info['missing_count_before']}，"
                        f"填充值={info.get('fill_value')}"
                    )

        if drop_row_summary:
            lines.append(
                f"- 缺失值删行汇总：针对列 {drop_row_summary['columns']} 删除缺失行，"
                f"删除行数={drop_row_summary['rows_removed']}，"
                f"处理前行数={drop_row_summary['rows_before']}，"
                f"处理后行数={drop_row_summary['rows_after']}"
            )

        if drop_column_summary:
            lines.append(
                f"- 缺失值删列汇总：删除列 {drop_column_summary['columns']}，"
                f"删除列数={drop_column_summary['columns_removed']}，"
                f"处理前列数={drop_column_summary['columns_before']}，"
                f"处理后列数={drop_column_summary['columns_after']}"
            )

    if outlier_logs:
        lines.append("### 异常值处理")

        column_methods = outlier_logs.get("column_methods", {})
        drop_row_summary = outlier_logs.get("drop_row_summary")
        drop_column_summary = outlier_logs.get("drop_column_summary")

        if column_methods:
            for col, info in column_methods.items():
                if info["method"] == "drop_row":
                    lines.append(
                        f"- {col}: 方法=删除异常值所在行，异常值数={info['outlier_count_before']}，"
                        f"下界={info['lower_bound']}，上界={info['upper_bound']}"
                    )
                elif info["method"] == "drop_column":
                    lines.append(
                        f"- {col}: 方法=删除整列，异常值数={info['outlier_count_before']}，"
                        f"下界={info['lower_bound']}，上界={info['upper_bound']}"
                    )
                else:
                    lines.append(
                        f"- {col}: 方法={info['method']}，处理前异常值数={info['outlier_count_before']}，"
                        f"处理后异常值数={info.get('outlier_count_after')}，"
                        f"下界={info['lower_bound']}，上界={info['upper_bound']}"
                    )

        if drop_row_summary:
            lines.append(
                f"- 异常值删行汇总：针对列 {drop_row_summary['columns']} 删除异常值所在行，"
                f"删除行数={drop_row_summary['rows_removed']}，"
                f"处理前行数={drop_row_summary['rows_before']}，"
                f"处理后行数={drop_row_summary['rows_after']}"
            )

        if drop_column_summary:
            lines.append(
                f"- 异常值删列汇总：删除列 {drop_column_summary['columns']}，"
                f"删除列数={drop_column_summary['columns_removed']}，"
                f"处理前列数={drop_column_summary['columns_before']}，"
                f"处理后列数={drop_column_summary['columns_after']}"
            )

    if not duplicate_logs and not missing_logs and not outlier_logs:
        lines.append("- 未执行预处理。")

    return lines

def build_markdown_report(
    eda_result: dict,
    summary_text: str,
    preprocess_logs: dict | None = None,
    source_mode: str = "原始数据"
) -> str:
    meta = eda_result["meta"]
    schema = eda_result["schema"]
    quality = eda_result["quality"]
    numeric_summary = eda_result["numeric_summary"]
    categorical_summary = eda_result["categorical_summary"]
    datetime_summary = eda_result["datetime_summary"]

    schema_name_map = {
        "numeric_cols": "数值字段",
        "categorical_cols": "类别字段",
        "datetime_cols": "时间字段",
        "boolean_cols": "布尔字段",
        "text_cols": "文本字段",
        "id_like_cols": "疑似ID字段",
    }

    lines = []
    lines.append("# 自动化 EDA 分析报告")
    lines.append("")

    lines.append("## 1. 数据概况")
    lines.append(f"- 文件名：{meta['file_name']}")
    lines.append(f"- 当前分析数据：{source_mode}")
    lines.append(f"- 行数：{meta['n_rows']}")
    lines.append(f"- 列数：{meta['n_cols']}")
    lines.append(f"- 内存占用：{meta['memory_usage_mb']} MB")
    lines.append("")

    lines.append("## 2. 字段类型识别")
    for k, v in schema.items():
        lines.append(f"- {schema_name_map.get(k, k)}：{', '.join(v) if v else '无'}")
    lines.append("")

    lines.append("## 3. 数据质量检查")
    lines.append(f"- 重复记录数：{quality['duplicate_count']}")
    lines.append(f"- 高缺失字段：{', '.join(quality['high_missing_cols']) if quality['high_missing_cols'] else '无'}")
    lines.append(f"- 常量字段：{', '.join(quality['constant_cols']) if quality['constant_cols'] else '无'}")
    lines.append("")

    lines.append("### 缺失率")
    for col, ratio in quality["missing_ratio_by_col"].items():
        lines.append(f"- {col}: {ratio}")
    lines.append("")

    lines.append("### 异常值比例")
    for col, ratio in quality["outlier_ratio_by_col"].items():
        lines.append(f"- {col}: {ratio}")
    lines.append("")

    lines.append("## 4. 预处理说明")
    lines.extend(_format_preprocess_logs(preprocess_logs))
    lines.append("")

    lines.append("## 5. 数值字段摘要")
    if numeric_summary:
        for col, item in numeric_summary.items():
            lines.append(
                f"- {col}: mean={item['mean']}, median={item['median']}, "
                f"std={item['std']}, min={item['min']}, max={item['max']}, "
                f"missing_ratio={item['missing_ratio']}"
            )
    else:
        lines.append("- 无")
    lines.append("")

    lines.append("## 6. 类别字段摘要")
    if categorical_summary:
        for col, item in categorical_summary.items():
            lines.append(
                f"- {col}: unique_count={item['unique_count']}, "
                f"missing_ratio={item['missing_ratio']}, top_values={item['top_values']}"
            )
    else:
        lines.append("- 无")
    lines.append("")

    lines.append("## 7. 时间字段摘要")
    if datetime_summary:
        for col, item in datetime_summary.items():
            lines.append(
                f"- {col}: min_date={item['min_date']}, max_date={item['max_date']}"
            )
    else:
        lines.append("- 无")
    lines.append("")

    lines.append("## 8. AI / 规则版摘要")
    lines.append(summary_text)
    lines.append("")

    return "\n".join(lines)