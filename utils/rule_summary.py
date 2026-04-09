from __future__ import annotations


def generate_rule_summary(eda_result: dict) -> str:
    meta = eda_result["meta"]
    schema = eda_result["schema"]
    quality = eda_result["quality"]
    numeric_summary = eda_result["numeric_summary"]
    categorical_summary = eda_result["categorical_summary"]

    lines = []
    lines.append("## 一、数据概况")
    lines.append(
        f"- 数据集共 {meta['n_rows']} 行、{meta['n_cols']} 列，"
        f"包含 {len(schema['numeric_cols'])} 个数值字段、"
        f"{len(schema['categorical_cols'])} 个类别字段、"
        f"{len(schema['datetime_cols'])} 个时间字段。"
    )

    lines.append("\n## 二、关键发现")
    if numeric_summary:
        top_numeric = list(numeric_summary.keys())[:3]
        for col in top_numeric:
            item = numeric_summary[col]
            lines.append(
                f"- 数值字段 `{col}` 的均值为 {item['mean']}，中位数为 {item['median']}，"
                f"区间约在 [{item['min']}, {item['max']}]。"
            )
    if categorical_summary:
        top_cat = list(categorical_summary.keys())[:3]
        for col in top_cat:
            top_values = categorical_summary[col]["top_values"]
            if top_values:
                first_key = next(iter(top_values.keys()))
                first_val = top_values[first_key]
                lines.append(
                    f"- 类别字段 `{col}` 中，出现最多的是 `{first_key}`，频数为 {first_val}。"
                )

    lines.append("\n## 三、数据质量提醒")
    lines.append(f"- 重复记录数：{quality['duplicate_count']}。")
    if quality["high_missing_cols"]:
        lines.append(f"- 高缺失字段：{', '.join(quality['high_missing_cols'])}。")
    else:
        lines.append("- 未发现高缺失字段。")

    high_outlier_cols = [
        col for col, ratio in quality["outlier_ratio_by_col"].items()
        if ratio >= 0.05
    ]
    if high_outlier_cols:
        lines.append(f"- 以下字段异常值比例相对较高：{', '.join(high_outlier_cols)}。")
    else:
        lines.append("- 未发现异常值比例明显偏高的数值字段。")

    if quality["constant_cols"]:
        lines.append(f"- 常量字段：{', '.join(quality['constant_cols'])}。")

    lines.append("\n## 四、后续建议")
    lines.append("- 对高缺失字段先判断业务含义，再决定删除、填补或单独标记。")
    lines.append("- 对异常值比例较高的字段，建议进一步核查数据录入和业务极端情况。")
    lines.append("- 若存在明确业务目标变量，可继续做分组分析、显著性检验或建模。")

    return "\n".join(lines)
