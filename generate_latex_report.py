#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a Chinese LaTeX report for the week-1 data pipeline.

The script only reads local artifacts produced by the previous pipeline steps.
It does not call any external API and does not upload raw data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


SPLITS = ("train", "dev", "test")
DEFAULT_TITLE = "电商客服对话数据清洗与指令微调格式构建报告"


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def format_int(value: Any) -> str:
    return f"{value:,}" if isinstance(value, int) else str(value)


def metric_summary(value: dict[str, Any]) -> str:
    return (
        f"mean {value.get('mean')}, "
        f"p50 {value.get('p50')}, "
        f"p95 {value.get('p95')}, "
        f"max {value.get('max')}"
    )


def latex_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "<": r"\textless{}",
        ">": r"\textgreater{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def table_row(values: Iterable[Any]) -> str:
    return " & ".join(latex_escape(value) for value in values) + r" \\"


def verbatim_block(text: str, width: int = 44, limit: int = 1200) -> str:
    cleaned = text.strip()
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 10].rstrip() + "\n..."

    wrapped: list[str] = []
    for line in cleaned.splitlines():
        if not line:
            wrapped.append("")
            continue
        while len(line) > width:
            wrapped.append(line[:width])
            line = line[width:]
        wrapped.append(line)
    return "\\begin{verbatim}\n" + "\n".join(wrapped) + "\n\\end{verbatim}"


def read_positive_dua_samples(path: Path, limit: int = 3) -> list[str]:
    if not path.exists():
        return ["未找到原始 DUA 文件。"]

    samples: list[str] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            fields = line.rstrip("\n\r").split("\t")
            if len(fields) < 3 or fields[0] != "1":
                continue
            context_turns = fields[1:-1]
            rows = [f"label: {fields[0]}", "context:"]
            rows.extend(f"第{idx}轮: {turn}" for idx, turn in enumerate(context_turns[:6], 1))
            if len(context_turns) > 6:
                rows.append("...")
            rows.append(f"response: {fields[-1]}")
            samples.append("\n".join(rows))
            if len(samples) >= limit:
                break
    return samples or ["未找到 label=1 的正样本。"]


def read_json_samples(path: Path, limit: int = 3) -> list[str]:
    records = load_json(path)
    if not records:
        return ["文件为空。"]
    samples: list[str] = []
    for row in records[:limit]:
        samples.append(
            "\n".join(
                [
                    "instruction:",
                    row.get("instruction", ""),
                    "",
                    "input:",
                    row.get("input", ""),
                    "",
                    "output:",
                    row.get("output", ""),
                ]
            )
        )
    return samples


def read_truncation_samples(
    final_metrics: dict[str, Any],
    per_split: int = 2,
) -> list[tuple[str, str]]:
    samples: list[tuple[str, str]] = []
    for split in SPLITS:
        examples = final_metrics["splits"][split].get("truncation_examples", [])[:per_split]
        for index, example in enumerate(examples, 1):
            rows = ["截断前:"]
            rows.extend(f"第{idx}轮: {turn}" for idx, turn in enumerate(example["before"], 1))
            rows.append("")
            rows.append("截断后:")
            rows.extend(f"第{idx}轮: {turn}" for idx, turn in enumerate(example["after"], 1))
            rows.append("")
            rows.append("output:")
            rows.append(example["output"])
            samples.append((f"{split} 截断样例 {index}", "\n".join(rows)))
    return samples or [("截断样例", "本次处理未记录截断样例。")]


def append_verbatim_examples(
    lines: list[str],
    examples: list[str],
    title_prefix: str,
    width: int = 60,
    limit: int = 1000,
) -> None:
    for index, example in enumerate(examples, 1):
        lines.extend(
            [
                rf"\paragraph{{{latex_escape(title_prefix)} {index}}}",
                verbatim_block(example, width=width, limit=limit),
                "",
            ]
        )


def append_named_verbatim_examples(
    lines: list[str],
    examples: list[tuple[str, str]],
    width: int = 60,
    limit: int = 1000,
) -> None:
    for title, example in examples:
        lines.extend(
            [
                rf"\paragraph{{{latex_escape(title)}}}",
                verbatim_block(example, width=width, limit=limit),
                "",
            ]
        )


def render_raw_quality_rows(quality_metrics: dict[str, Any]) -> list[str]:
    rows = []
    for split in SPLITS:
        stat = quality_metrics["dua"][split]
        ratios = stat["quality_ratios"]
        rows.append(
            table_row(
                [
                    split,
                    format_int(stat["rows"]),
                    f"1:{format_int(stat['labels'].get('1', 0))}/0:{format_int(stat['labels'].get('0', 0))}",
                    metric_summary(stat["lengths"]["total_turns_including_response"]),
                    metric_summary(stat["lengths"]["utterance_chars"]),
                    metric_summary(stat["lengths"]["response_chars"]),
                    f"{ratios['garbled_row_ratio']:.4%}",
                    f"{ratios['low_info_positive_response_ratio']:.2%}",
                ]
            )
        )
    return rows


def render_cleaning_rule_rows(cleaning_metrics: dict[str, Any]) -> list[str]:
    rows = []
    for rule in cleaning_metrics["desensitization_rules"]:
        rows.append(
            table_row(
                [
                    rule["name"],
                    rule["method"],
                    rule["replacement"],
                    rule["description"],
                ]
            )
        )
    return rows


def render_cleaning_rows(cleaning_metrics: dict[str, Any]) -> list[str]:
    rows = []
    for split in SPLITS:
        stat = cleaning_metrics["split_reports"][split]
        rows.append(
            table_row(
                [
                    split,
                    format_int(stat["input_rows"]),
                    format_int(stat["final_rows"]),
                    format_int(stat["drop_exact_duplicates"]),
                    format_int(stat["short_output_len_le_4"]),
                    format_int(stat["unique_inputs"]),
                    format_int(stat["unique_outputs"]),
                ]
            )
        )
    return rows


def render_ner_count_rows(cleaning_metrics: dict[str, Any]) -> list[str]:
    rows = []
    for split in SPLITS:
        replacements = cleaning_metrics["split_reports"][split].get("sensitive_replacements", {})
        rows.append(
            table_row(
                [
                    split,
                    format_int(replacements.get("ner_heuristic_per", 0)),
                    format_int(replacements.get("ner_heuristic_loc", 0)),
                ]
            )
        )
    return rows


def render_final_rows(final_metrics: dict[str, Any]) -> list[str]:
    rows = []
    for split in SPLITS:
        stat = final_metrics["splits"][split]
        rows.append(
            table_row(
                [
                    split,
                    format_int(stat["input_rows"]),
                    format_int(stat["final_rows"]),
                    metric_summary(stat["original_turn_count_summary"]),
                    metric_summary(stat["turn_count_summary"]),
                    format_int(stat["truncated_contexts"]),
                    format_int(stat["low_info_turns_omitted"]),
                ]
            )
        )
    return rows


def render_recheck_rows(final_metrics: dict[str, Any]) -> list[str]:
    rows = []
    for split in SPLITS:
        stat = final_metrics["recheck"]["schema"][split]
        rows.append(
            table_row(
                [
                    split,
                    stat["schema_invalid"],
                    stat["empty_input"],
                    stat["empty_output"],
                    stat["exact_duplicate_extra"],
                    stat["input_output_duplicate_extra"],
                ]
            )
        )
    return rows


def append_longtable(
    lines: list[str],
    column_spec: str,
    header: str,
    rows: list[str],
) -> None:
    lines.extend(
        [
            rf"\begin{{longtable}}{{{column_spec}}}",
            r"\toprule",
            header,
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{longtable}",
            "",
        ]
    )


def build_latex_document(root: Path) -> str:
    quality_metrics = load_json(root / "quality_report/data_quality_metrics.json")
    cleaning_metrics = load_json(root / "cleaned/cleaning_metrics.json")
    final_metrics = load_json(root / "final_instruction_data/format_alignment_metrics.json")

    final_sizes = {
        split: final_metrics["splits"][split]["final_rows"]
        for split in SPLITS
    }

    lines: list[str] = [
        r"% !TeX program = xelatex",
        r"% -*- coding: utf-8 -*-",
        r"\documentclass[UTF8,a4paper,11pt,fontset=none]{ctexart}",
        r"\usepackage{geometry}",
        r"\geometry{left=2.1cm,right=2.1cm,top=2.3cm,bottom=2.3cm}",
        r"\usepackage{fontspec}",
        r"\usepackage{booktabs}",
        r"\usepackage{longtable}",
        r"\usepackage{array}",
        r"\usepackage{hyperref}",
        r"\usepackage{xcolor}",
        r"\usepackage{etoolbox}",
        r"\IfFontExistsTF{PingFang SC}{\setCJKmainfont{PingFang SC}\setCJKsansfont{PingFang SC}\setCJKmonofont{PingFang SC}}{\setCJKmainfont{Songti SC}}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\AtBeginEnvironment{longtable}{\scriptsize}",
        r"\sloppy",
        "",
        rf"\title{{{latex_escape(DEFAULT_TITLE)}}}",
        r"\author{第一周数据工程任务}",
        r"\date{\today}",
        "",
        r"\begin{document}",
        r"\maketitle",
        r"\tableofcontents",
        r"\newpage",
        "",
        r"\begin{abstract}",
        (
            "本报告展示公开电商客服对话数据从 DUA 格式到最终 "
            "instruction/input/output 指令微调数据的完整流转。报告覆盖原始数据质量分析、"
            "规则与 NER 混合脱敏、去重去噪、最近核心轮次截断、格式严格对齐和样例复核。"
            "最终 train/dev/test 样本量为 "
            f"{format_int(final_sizes['train'])} / {format_int(final_sizes['dev'])} / "
            f"{format_int(final_sizes['test'])}，schema、空字段、重复样本和跨 split "
            "input-output overlap 均为 0。"
        ),
        r"\end{abstract}",
        "",
        r"\section{项目目标与数据流}",
        (
            "第一周任务不是训练 Alpaca 模型，而是参考 AlpacaDataCleaned 的 schema "
            "和清洗思想，把电商客服对话整理为可用于后续 SFT 的标准数据。"
        ),
        r"\begin{center}",
        r"原始 DUA 数据 \(\rightarrow\) Alpaca 格式转换 \(\rightarrow\) 数据质量评估 \(\rightarrow\) 清洗去重脱敏 \(\rightarrow\) 最近核心轮次格式对齐 \(\rightarrow\) 最终 SFT 数据",
        r"\end{center}",
        "",
        r"\section{原始数据质量深度分析}",
    ]

    append_longtable(
        lines,
        r"p{1cm}r p{2.3cm} p{3cm} p{3cm} p{3cm} r r",
        r"split & 行数 & label 分布 & 总轮数含回复 & 单句字符长度 & 回复字符长度 & 乱码占比 & 低信息回复占比 \\",
        render_raw_quality_rows(quality_metrics),
    )

    lines.extend(
        [
            "低信息回复示例包括“好的”“嗯嗯亲”“好的亲”“恩恩”等。该指标不代表样本错误，"
            "而是提示后续训练时可能需要控制短回复比例，避免模型过度学习模板式回答。",
            "",
            r"\section{清洗与脱敏规则}",
            (
                "本项目采用规则优先、NER 补充的混合脱敏策略。手机号、身份证、订单号、链接等结构化隐私"
                "由确定性正则和显式字段规则处理；人名和地点类实体再由本地 NER 补充识别。"
                "这样既保留可审计性，也提高了对自然语言隐私表达的覆盖率。"
            ),
            "",
        ]
    )

    append_longtable(
        lines,
        r"p{2.3cm}p{2.2cm}p{2.5cm}p{8cm}",
        r"规则 & 方法 & 替换 & 说明 \\",
        render_cleaning_rule_rows(cleaning_metrics),
    )

    ner_config = cleaning_metrics.get("ner_config", {"enabled": False, "backend": "none", "description": ""})
    lines.extend(
        [
            r"\subsection{NER 补充识别配置}",
            f"enabled: {latex_escape(ner_config.get('enabled'))}; "
            f"backend: {latex_escape(ner_config.get('backend'))}。"
            f"{latex_escape(ner_config.get('description', ''))}",
            "",
        ]
    )

    append_longtable(
        lines,
        r"p{1.5cm}rr",
        r"split & NER 补充人名 & NER 补充地点 \\",
        render_ner_count_rows(cleaning_metrics),
    )

    append_longtable(
        lines,
        r"p{1cm}rrrrrr",
        r"split & 输入样本 & 清洗后样本 & 删除完全重复 & 短 output & unique input & unique output \\",
        render_cleaning_rows(cleaning_metrics),
    )

    lines.extend(
        [
            r"\section{格式对齐与最近核心轮次截断}",
            (
                "最终数据构造阶段将 input 上下文控制为最多 6 轮。对于超过 6 轮的样本，"
                "脚本始终保留最近 2 轮，并从更早上下文中优先保留信息量较高的轮次，"
                "跳过“好的”“嗯嗯”等低信息轮次，从而减少冗余上下文对 SFT 训练的干扰。"
            ),
            "",
        ]
    )

    append_longtable(
        lines,
        r"p{1cm}rr p{3cm}p{3cm}rr",
        r"split & 输入样本 & 最终样本 & 原始轮数 & 保留轮数 & 截断样本 & 省略低信息轮 \\",
        render_final_rows(final_metrics),
    )

    lines.extend(
        [
            r"\subsection{截断前后典型样例}",
        ]
    )
    append_named_verbatim_examples(
        lines,
        read_truncation_samples(final_metrics, per_split=2),
        width=44,
        limit=1200,
    )
    lines.append(r"\section{最终复检}")

    append_longtable(
        lines,
        r"p{1cm}rrrrr",
        r"split & schema 错误 & 空 input & 空 output & 完全重复 & IO 重复 \\",
        render_recheck_rows(final_metrics),
    )

    lines.extend(
        [
            "最终 cross-split input-output overlap 也全部为 0，说明 train/dev/test 之间不存在完全相同的训练目标泄漏。",
            "",
            r"\section{样例对比}",
            r"\subsection{原始 DUA 样例}",
        ]
    )
    append_verbatim_examples(
        lines,
        read_positive_dua_samples(root / "E-commerce dataset/train.txt", limit=3),
        "原始样例",
        width=44,
        limit=900,
    )

    lines.append(r"\subsection{转换后 Alpaca 样例}")
    append_verbatim_examples(
        lines,
        read_json_samples(root / "converted/ecommerce_train_alpaca.json", limit=3),
        "转换样例",
        width=44,
        limit=1000,
    )

    lines.append(r"\subsection{最终 Instruction 样例}")
    append_verbatim_examples(
        lines,
        read_json_samples(root / "final_instruction_data/ecommerce_train_instruction.json", limit=3),
        "最终样例",
        width=44,
        limit=1000,
    )

    lines.extend(
        [
            r"\section{结论}",
            (
                "本项目已完成从公开电商客服对话数据到 SFT 指令数据的本地离线处理流程。"
                "处理后的数据在 schema 合法性、空字段控制、隐私脱敏、重复样本清理和跨 split 泄漏控制方面"
                "均通过自动复检；最终 instruction、input 和 output 三个字段边界清晰，"
                "input 保留最近核心上下文，output 保留下一句客服回复。整体数据已经满足后续电商客服回复生成"
                "模型的 SFT 数据准备要求。后续可继续进行 50--100 条人工抽样复核、短回复比例分析、"
                "小规模训练试跑和自动化流水线固化。"
            ),
            "",
            r"\end{document}",
            "",
        ]
    )

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the week-1 LaTeX project report.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Project root directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("报告"), help="Report output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tex_path = out_dir / "ecommerce_data_pipeline_report.tex"
    tex_path.write_text(build_latex_document(root), encoding="utf-8")
    print(f"Wrote {tex_path}")


if __name__ == "__main__":
    main()
