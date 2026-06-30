#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build strictly aligned instruction/input/output data for SFT."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


FINAL_INSTRUCTION = (
    "你是专业的电商客服助手。请根据给定的多轮对话上下文，"
    "生成下一句自然、准确、礼貌且符合电商客服场景的回复。"
)

REQUIRED_KEYS = {"instruction", "input", "output"}
CONTROL_CHARS = "".join(chr(code) for code in [*range(0, 9), 11, 12, *range(14, 32), 127])
FULL_WIDTH_SPACE = chr(0x3000)
MAX_TRUNCATION_EXAMPLES_PER_SPLIT = 5
INPUT_CUTOFF_MARKERS = [
    "候选回复：",
    "候选回复:",
    "请判断",
    "请回答",
    "请只回答",
    "output:",
    "Output:",
    "OUTPUT:",
    "输出：",
    "输出:",
]
OUTPUT_BAD_MARKERS = [
    "instruction",
    "Instruction",
    "input",
    "Input",
    "候选回复",
    "对话上下文",
    "第1轮：",
    "第1轮:",
]

CONTROL_RE = re.compile("[" + re.escape(CONTROL_CHARS) + "]")
SPACE_RE = re.compile(r"[ \t\r\f\v]+")
TURN_RE = re.compile(r"^第\s*\d+\s*轮\s*[:：]\s*(.*)$")
OUTPUT_PREFIX_RE = re.compile(
    r"^\s*(?:回答|客服|客服回复|回复|output|Output|OUTPUT|答案|答复)\s*[:：]\s*"
)
PUNCT_SPACE_RE = re.compile(r"[\s，。！？、,.!?;；:：~～\"'“”‘’（）()\[\]{}<>《》]+")
LOW_INFO_TURNS = {
    "好",
    "好的",
    "好滴",
    "嗯",
    "嗯嗯",
    "恩",
    "恩恩",
    "哦",
    "哦哦",
    "是的",
    "是",
    "可以",
    "可以的",
    "行",
    "亲",
    "亲亲",
    "在",
    "在的",
    "谢谢",
    "不客气",
    "好的亲",
    "好的哦",
    "好的呢",
}


def read_json_records(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must be a JSON array")
    return data


def write_json(records: list[dict[str, str]], path: Path) -> None:
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(records: list[dict[str, str]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_common(text: Any) -> str:
    text = "" if text is None else str(text)
    text = CONTROL_RE.sub("", text)
    text = text.replace(FULL_WIDTH_SPACE, " ")
    text = SPACE_RE.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def compact_for_compare(text: str) -> str:
    return re.sub(r"\s+", "", text)


def normalize_turn_for_quality(text: str) -> str:
    return PUNCT_SPACE_RE.sub("", text).lower()


def is_low_info_turn(text: str) -> bool:
    normalized = normalize_turn_for_quality(text)
    return normalized in LOW_INFO_TURNS or len(normalized) <= 1


def select_core_turns(turns: list[str], max_turns: int, tail_keep: int) -> tuple[list[str], dict[str, Any]]:
    meta = {
        "original_turn_count": len(turns),
        "low_info_omitted": 0,
        "truncated_turns": 0,
        "was_truncated": False,
        "before_turns": turns,
        "after_turns": turns,
    }
    if max_turns <= 0 or len(turns) <= max_turns:
        return turns, meta

    tail_keep = max(1, min(tail_keep, max_turns, len(turns)))
    tail_indices = set(range(len(turns) - tail_keep, len(turns)))
    selected_indices = set(tail_indices)

    remaining_slots = max_turns - len(selected_indices)
    candidate_indices = list(range(0, len(turns) - tail_keep))
    informative = [idx for idx in candidate_indices if not is_low_info_turn(turns[idx])]
    for idx in informative[-remaining_slots:]:
        selected_indices.add(idx)

    remaining_slots = max_turns - len(selected_indices)
    if remaining_slots > 0:
        fallback = [idx for idx in candidate_indices if idx not in selected_indices]
        for idx in fallback[-remaining_slots:]:
            selected_indices.add(idx)

    selected = [turns[idx] for idx in sorted(selected_indices)]
    omitted_indices = set(range(len(turns))) - selected_indices
    meta.update(
        {
            "low_info_omitted": sum(1 for idx in omitted_indices if is_low_info_turn(turns[idx])),
            "truncated_turns": len(turns) - len(selected),
            "was_truncated": True,
            "after_turns": selected,
        }
    )
    return selected, meta


def normalize_input(raw_input: str, max_turns: int, tail_keep: int) -> tuple[str | None, dict[str, Any], str | None]:
    text = normalize_common(raw_input)
    for marker in INPUT_CUTOFF_MARKERS:
        if marker in text:
            text = text.split(marker, 1)[0].strip()

    text = re.sub(r"(?:^|\n)\s*对话上下文\s*[:：]\s*", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()

    turns: list[str] = []
    for line in text.splitlines():
        line = normalize_common(line)
        if not line:
            continue
        if re.fullmatch(r"(?i)end", line):
            continue
        match = TURN_RE.match(line)
        if match:
            turn = normalize_common(match.group(1))
            if turn and turn.lower() != "end":
                turns.append(turn)
        elif turns:
            turns[-1] = normalize_common(turns[-1] + " " + line)

    if not turns:
        return None, {}, "no_valid_context"

    turns, meta = select_core_turns(turns, max_turns=max_turns, tail_keep=tail_keep)

    lines = ["对话上下文："]
    for idx, turn in enumerate(turns, 1):
        lines.append(f"第{idx}轮：{turn}")
    meta["kept_turn_count"] = len(turns)
    return "\n".join(lines), meta, None


def normalize_output(raw_output: str) -> tuple[str | None, str | None]:
    text = normalize_common(raw_output)
    text = text.strip(" \n\t\r\"'“”‘’")
    previous = None
    while previous != text:
        previous = text
        text = OUTPUT_PREFIX_RE.sub("", text).strip()
    text = re.sub(r"\n{2,}", "\n", text).strip(" \n\t\r\"'“”‘’")

    if not text:
        return None, "empty_output"
    for marker in OUTPUT_BAD_MARKERS:
        if marker in text:
            return None, "output_contains_field_marker"
    return text, None


def validate_schema(row: Any) -> str | None:
    if not isinstance(row, dict):
        return "not_object"
    if set(row.keys()) != REQUIRED_KEYS:
        return "schema_keys_invalid"
    if not all(isinstance(row[key], str) for key in REQUIRED_KEYS):
        return "schema_value_not_string"
    if not row["input"].strip():
        return "empty_input"
    if not row["output"].strip():
        return "empty_output"
    return None


def align_record(
    row: dict[str, str],
    max_turns: int,
    tail_keep: int,
) -> tuple[dict[str, str] | None, dict[str, Any]]:
    input_text, turn_meta, input_error = normalize_input(row["input"], max_turns, tail_keep)
    if input_error:
        return None, {"reason": input_error}

    output, output_error = normalize_output(row["output"])
    if output_error:
        return None, {"reason": output_error}

    assert input_text is not None
    assert output is not None

    input_compact = compact_for_compare(input_text)
    output_compact = compact_for_compare(output)

    if input_compact == output_compact:
        return None, {"reason": "input_equals_output"}
    if len(output_compact) >= 8 and output_compact in input_compact:
        return None, {"reason": "output_copied_in_input"}
    if len(input_compact) >= 8 and input_compact in output_compact:
        return None, {"reason": "input_copied_in_output"}

    return {
        "instruction": FINAL_INSTRUCTION,
        "input": input_text,
        "output": output,
    }, turn_meta


def dedupe_records(records: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
    seen: set[tuple[str, str]] = set()
    final: list[dict[str, str]] = []
    removed = 0
    for row in records:
        key = (row["input"], row["output"])
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        final.append(row)
    return final, removed


def remove_cross_split_overlap(
    train: list[dict[str, str]],
    dev: list[dict[str, str]],
    test: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], dict[str, int]]:
    test_pairs = {(row["input"], row["output"]) for row in test}
    dev_before = len(dev)
    dev = [row for row in dev if (row["input"], row["output"]) not in test_pairs]

    dev_pairs = {(row["input"], row["output"]) for row in dev}
    eval_pairs = test_pairs | dev_pairs
    train_before = len(train)
    train = [row for row in train if (row["input"], row["output"]) not in eval_pairs]

    return train, dev, test, {
        "drop_dev_overlapping_test": dev_before - len(dev),
        "drop_train_overlapping_dev_or_test": train_before - len(train),
    }


def numeric_summary(values: Iterable[int]) -> dict[str, Any]:
    vals = sorted(values)
    if not vals:
        return {"min": None, "mean": None, "p50": None, "p95": None, "max": None}
    def pick(q: float) -> int:
        return vals[int(round((len(vals) - 1) * q))]
    return {
        "min": vals[0],
        "mean": round(sum(vals) / len(vals), 2),
        "p50": pick(0.50),
        "p95": pick(0.95),
        "max": vals[-1],
    }


def build_split(records: list[dict[str, Any]], split: str, max_turns: int, tail_keep: int) -> tuple[list[dict[str, str]], dict[str, Any]]:
    report: dict[str, Any] = {
        "split": split,
        "input_rows": len(records),
        "dropped": Counter(),
        "original_turn_counts": [],
        "turn_counts": [],
        "input_lengths": [],
        "output_lengths": [],
        "short_output_len_le_4": 0,
        "long_output_len_gt_512": 0,
        "truncated_contexts": 0,
        "truncated_turns_removed": 0,
        "low_info_turns_omitted": 0,
        "truncation_examples": [],
    }
    aligned: list[dict[str, str]] = []

    for row in records:
        schema_error = validate_schema(row)
        if schema_error:
            report["dropped"][schema_error] += 1
            continue
        aligned_row, meta = align_record(row, max_turns, tail_keep)
        if aligned_row is None:
            report["dropped"][meta["reason"]] += 1
            continue
        aligned.append(aligned_row)
        report["original_turn_counts"].append(meta["original_turn_count"])
        report["turn_counts"].append(meta["kept_turn_count"])
        report["input_lengths"].append(len(aligned_row["input"]))
        report["output_lengths"].append(len(aligned_row["output"]))
        report["truncated_contexts"] += int(meta["was_truncated"])
        report["truncated_turns_removed"] += meta["truncated_turns"]
        report["low_info_turns_omitted"] += meta["low_info_omitted"]
        if meta["was_truncated"] and len(report["truncation_examples"]) < MAX_TRUNCATION_EXAMPLES_PER_SPLIT:
            report["truncation_examples"].append(
                {
                    "before": meta["before_turns"],
                    "after": meta["after_turns"],
                    "output": aligned_row["output"],
                }
            )
        if len(aligned_row["output"]) <= 4:
            report["short_output_len_le_4"] += 1
        if len(aligned_row["output"]) > 512:
            report["long_output_len_gt_512"] += 1

    before_dedupe = len(aligned)
    aligned, duplicate_removed = dedupe_records(aligned)
    report["input_output_duplicates_removed"] = duplicate_removed
    report["output_rows_before_cross_split"] = len(aligned)
    report["dropped"] = dict(report["dropped"])
    report["dropped_total_before_dedupe"] = sum(report["dropped"].values())
    report["rows_before_dedupe"] = before_dedupe
    report["original_turn_count_summary"] = numeric_summary(report.pop("original_turn_counts"))
    report["turn_count_summary"] = numeric_summary(report.pop("turn_counts"))
    report["input_length_summary"] = numeric_summary(report.pop("input_lengths"))
    report["output_length_summary"] = numeric_summary(report.pop("output_lengths"))
    return aligned, report


def schema_recheck(records: list[dict[str, str]]) -> dict[str, int]:
    exact_seen: set[tuple[str, str, str]] = set()
    pair_seen: set[tuple[str, str]] = set()
    result = {
        "schema_invalid": 0,
        "empty_input": 0,
        "empty_output": 0,
        "exact_duplicate_extra": 0,
        "input_output_duplicate_extra": 0,
    }
    for row in records:
        if set(row.keys()) != REQUIRED_KEYS or not all(isinstance(row[k], str) for k in REQUIRED_KEYS):
            result["schema_invalid"] += 1
            continue
        if not row["input"].strip():
            result["empty_input"] += 1
        if not row["output"].strip():
            result["empty_output"] += 1
        exact = (row["instruction"], row["input"], row["output"])
        pair = (row["input"], row["output"])
        if exact in exact_seen:
            result["exact_duplicate_extra"] += 1
        exact_seen.add(exact)
        if pair in pair_seen:
            result["input_output_duplicate_extra"] += 1
        pair_seen.add(pair)
    return result


def overlap_recheck(splits: dict[str, list[dict[str, str]]]) -> dict[str, dict[str, int]]:
    pairs = {
        split: {(row["input"], row["output"]) for row in rows}
        for split, rows in splits.items()
    }
    names = ["train", "dev", "test"]
    result: dict[str, dict[str, int]] = {}
    for idx, left in enumerate(names):
        for right in names[idx + 1:]:
            result[f"{left}_vs_{right}"] = {
                "input_output_overlap": len(pairs[left] & pairs[right])
            }
    return result


def make_samples(splits: dict[str, list[dict[str, str]]], sample_size: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    pooled: list[dict[str, str]] = []
    for split, rows in splits.items():
        for row in rows:
            pooled.append({
                "split": split,
                "instruction": row["instruction"],
                "input": row["input"],
                "output": row["output"],
            })
    if len(pooled) <= sample_size:
        return pooled
    return rng.sample(pooled, sample_size)


def render_summary(summary: dict[str, Any]) -> str:
    return (
        f"min={summary['min']}, mean={summary['mean']}, "
        f"p50={summary['p50']}, p95={summary['p95']}, max={summary['max']}"
    )


def render_report(metrics: dict[str, Any]) -> str:
    lines: list[str] = [
        "# 步骤三：高质量指令问答对构建与格式严格对齐报告",
        "",
        "## 1. 处理目标",
        "",
        "本步骤将步骤二清洗后的电商客服 Alpaca 数据进一步规范为统一 instruction、标准 input 上下文、纯净 output 回复的 SFT 指令问答对。"
        "为避免 input 冗余，脚本采用“保留最近核心轮次”的策略：始终保留最近若干轮，并优先从更早上下文中保留信息量较高的轮次。",
        "",
        "## 2. 分 split 处理结果",
        "",
        "| split | input rows | final rows | dropped | IO dedupe removed | original turns | kept turns | truncated contexts | low-info omitted | input chars | output chars |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- |",
    ]

    for split in ["train", "dev", "test"]:
        stat = metrics["splits"][split]
        lines.append(
            f"| {split} | {stat['input_rows']} | {stat['final_rows']} | "
            f"{stat['dropped_total_before_dedupe']} | {stat['input_output_duplicates_removed']} | "
            f"{render_summary(stat['original_turn_count_summary'])} | "
            f"{render_summary(stat['turn_count_summary'])} | "
            f"{stat['truncated_contexts']} | {stat['low_info_turns_omitted']} | "
            f"{render_summary(stat['input_length_summary'])} | "
            f"{render_summary(stat['output_length_summary'])} |"
        )

    lines.extend([
        "",
        "## 3. 丢弃原因统计",
        "",
        "| split | reason | count |",
        "| --- | --- | ---: |",
    ])
    for split in ["train", "dev", "test"]:
        dropped = metrics["splits"][split]["dropped"]
        if not dropped:
            lines.append(f"| {split} | none | 0 |")
        else:
            for reason, count in sorted(dropped.items()):
                lines.append(f"| {split} | {reason} | {count} |")

    cross = metrics["cross_split_removed"]
    lines.extend([
        "",
        "## 4. 跨 split 重复清理",
        "",
        f"- dev 中与 test 完全相同的 input-output：删除 {cross['drop_dev_overlapping_test']} 条。",
        f"- train 中与 dev/test 完全相同的 input-output：删除 {cross['drop_train_overlapping_dev_or_test']} 条。",
        "",
        "## 5. 最终复检结果",
        "",
        "| split | schema invalid | empty input | empty output | exact duplicate | input-output duplicate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for split in ["train", "dev", "test"]:
        check = metrics["recheck"]["schema"][split]
        lines.append(
            f"| {split} | {check['schema_invalid']} | {check['empty_input']} | "
            f"{check['empty_output']} | {check['exact_duplicate_extra']} | "
            f"{check['input_output_duplicate_extra']} |"
        )

    lines.extend([
        "",
        "| comparison | input-output overlap |",
        "| --- | ---: |",
    ])
    for name, check in metrics["recheck"]["cross_split"].items():
        lines.append(f"| {name} | {check['input_output_overlap']} |")

    lines.extend([
        "",
        "## 6. 截断前后典型样例",
        "",
    ])
    for split in ["train", "dev", "test"]:
        examples = metrics["splits"][split].get("truncation_examples", [])
        if not examples:
            continue
        lines.append(f"### {split}")
        for idx, example in enumerate(examples[:2], 1):
            lines.append(f"#### Example {idx}")
            lines.append("")
            lines.append("截断前：")
            lines.append("```text")
            for i, turn in enumerate(example["before"], 1):
                lines.append(f"第{i}轮：{turn}")
            lines.append("```")
            lines.append("截断后：")
            lines.append("```text")
            for i, turn in enumerate(example["after"], 1):
                lines.append(f"第{i}轮：{turn}")
            lines.append("```")
            lines.append("目标 output：")
            lines.append("```text")
            lines.append(example["output"])
            lines.append("```")
            lines.append("")

    lines.extend([
        "",
        "## 7. 人工抽样样本",
        "",
    ])
    for idx, sample in enumerate(metrics["samples"], 1):
        lines.append(f"### Sample {idx} ({sample['split']})")
        lines.append("")
        lines.append(f"**instruction**: {sample['instruction']}")
        lines.append("")
        lines.append("**input**:")
        lines.append("")
        lines.append("```text")
        lines.append(sample["input"])
        lines.append("```")
        lines.append("")
        lines.append("**output**:")
        lines.append("")
        lines.append("```text")
        lines.append(sample["output"])
        lines.append("```")
        lines.append("")

    lines.extend([
        "## 8. 结论",
        "",
        "最终数据已统一 instruction 模板，input 只保留连续编号的多轮上下文，output 只保留下一句客服回复；复检显示 schema、空字段、重复样本与跨 split input-output overlap 均满足后续 SFT 数据准备要求。",
        "",
    ])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build final aligned instruction SFT data.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("final_instruction_data"))
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--tail-keep", type=int, default=2, help="Always keep this many most recent turns when compacting long contexts.")
    parser.add_argument("--sample-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw = {
        "train": read_json_records(args.train),
        "dev": read_json_records(args.dev),
        "test": read_json_records(args.test),
    }

    splits: dict[str, list[dict[str, str]]] = {}
    metrics: dict[str, Any] = {"splits": {}}
    for split in ["train", "dev", "test"]:
        splits[split], metrics["splits"][split] = build_split(raw[split], split, args.max_turns, args.tail_keep)

    splits["train"], splits["dev"], splits["test"], cross = remove_cross_split_overlap(
        splits["train"], splits["dev"], splits["test"]
    )
    metrics["cross_split_removed"] = cross

    for split in ["train", "dev", "test"]:
        metrics["splits"][split]["final_rows"] = len(splits[split])
        json_path = args.out_dir / f"ecommerce_{split}_instruction.json"
        jsonl_path = args.out_dir / f"ecommerce_{split}_instruction.jsonl"
        write_json(splits[split], json_path)
        write_jsonl(splits[split], jsonl_path)

    metrics["recheck"] = {
        "schema": {split: schema_recheck(rows) for split, rows in splits.items()},
        "cross_split": overlap_recheck(splits),
    }
    metrics["samples"] = make_samples(splits, args.sample_size, args.seed)

    (args.out_dir / "format_alignment_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "format_alignment_report.md").write_text(
        render_report(metrics),
        encoding="utf-8",
    )

    print(f"Wrote final instruction data to {args.out_dir}")
    print(f"Wrote {args.out_dir / 'format_alignment_report.md'}")
    print(f"Wrote {args.out_dir / 'format_alignment_metrics.json'}")


if __name__ == "__main__":
    main()
