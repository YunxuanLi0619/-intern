#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate data exploration and quality reports for DUA and Alpaca-style data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


CONTROL_CHARS = "".join(chr(code) for code in [*range(0, 9), 11, 12, *range(14, 32), 127])
REPLACEMENT_CHAR = chr(0xFFFD)
COMMON_MOJIBAKE_TOKEN = "".join(chr(code) for code in (38175, 26020, 25335))

URL_RE = re.compile(r"https?://|www\.", re.I)
LONG_DIGIT_RE = re.compile(r"\d{8,}")
CONTROL_RE = re.compile("[" + re.escape(CONTROL_CHARS) + "]")
ESCAPED_CODE_RE = re.compile(r"\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4})")
PUNCT_SPACE_RE = re.compile(r"[\s，。！？、,.!?;；:：~～\"'“”‘’（）()\[\]{}<>《》]+")
LOW_INFO_REPLIES = {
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
    "不客气",
    "谢谢",
    "好的亲",
    "好的哦",
    "好的呢",
    "嗯嗯亲",
}
MERGED_INSTRUCTION_RE = re.compile(
    r"(?:^|\n)\s*(?:#+\s*)?\d*\.?\s*(Instruction|Input|Output)\s*:",
    re.I,
)
PLACEHOLDER_OUTPUT_RE = re.compile(
    r"^\s*(?:n/?a|none|null|no\s*output|<no\s*output>|无|无输出)\s*$",
    re.I,
)
TURN_RE = re.compile(r"^第\d+轮：", re.M)


def short(text: str, limit: int = 120) -> str:
    text = text.replace("\n", "\\n")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def signature(*parts: str) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(part.encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return h.hexdigest()


def pct(sorted_values: list[int], q: float) -> int | None:
    if not sorted_values:
        return None
    idx = int(round((len(sorted_values) - 1) * q))
    return sorted_values[idx]


def numeric_summary(values: Iterable[int]) -> dict[str, Any]:
    vals = sorted(values)
    if not vals:
        return {
            "min": None,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "min": vals[0],
        "mean": round(sum(vals) / len(vals), 2),
        "p50": pct(vals, 0.50),
        "p95": pct(vals, 0.95),
        "p99": pct(vals, 0.99),
        "max": vals[-1],
    }


def ratio(count: int, total: int) -> float:
    return round(count / total, 6) if total else 0.0


def normalize_reply(text: str) -> str:
    return PUNCT_SPACE_RE.sub("", text).lower()


def is_low_info_reply(text: str) -> bool:
    normalized = normalize_reply(text)
    return normalized in LOW_INFO_REPLIES or len(normalized) <= 1


def contains_garbled_text(text: str) -> bool:
    """Detect common mojibake markers without placing mojibake-looking text in reports."""

    return (
        REPLACEMENT_CHAR in text
        or COMMON_MOJIBAKE_TOKEN in text
        or ESCAPED_CODE_RE.search(text) is not None
    )


def bucket_counter(values: Iterable[int], buckets: list[tuple[str, int | None, int | None]]) -> dict[str, int]:
    counts = {name: 0 for name, _, _ in buckets}
    for value in values:
        for name, lower, upper in buckets:
            if (lower is None or value >= lower) and (upper is None or value <= upper):
                counts[name] += 1
                break
    return counts


def add_example(examples: dict[str, list[dict[str, Any]]], key: str, item: dict[str, Any]) -> None:
    bucket = examples.setdefault(key, [])
    if len(bucket) < 5:
        bucket.append(item)


def iter_alpaca(path: Path) -> Iterable[dict[str, Any]]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
        return

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} is not a JSON array")
    yield from data


def analyze_alpaca_split(path: Path, split: str) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "path": str(path),
        "rows": 0,
        "schema_invalid": 0,
        "empty_instruction": 0,
        "empty_input": 0,
        "empty_output": 0,
        "placeholder_output": 0,
        "control_chars": 0,
        "url_or_web_ref": 0,
        "merged_instruction_pattern": 0,
        "long_digit_sequence": 0,
        "short_output_chars_le_4": 0,
        "overlong_input_chars_gt_2048": 0,
        "overlong_output_chars_gt_512": 0,
        "examples": {},
    }

    exact = Counter()
    inputs = Counter()
    outputs = Counter()
    pairs = Counter()
    instruction_chars: list[int] = []
    input_chars: list[int] = []
    output_chars: list[int] = []
    turn_counts: list[int] = []
    output_line_counts: list[int] = []
    exact_sigs: set[str] = set()
    pair_sigs: set[str] = set()
    input_sigs: set[str] = set()
    output_sigs: set[str] = set()

    expected_keys = {"instruction", "input", "output"}
    for idx, row in enumerate(iter_alpaca(path), 1):
        stats["rows"] += 1
        if not isinstance(row, dict) or set(row.keys()) != expected_keys:
            stats["schema_invalid"] += 1
            add_example(stats["examples"], "schema_invalid", {"row": idx, "value": short(str(row))})
            continue
        if not all(isinstance(row[k], str) for k in expected_keys):
            stats["schema_invalid"] += 1
            add_example(stats["examples"], "schema_invalid", {"row": idx, "value": short(str(row))})
            continue

        instruction = row["instruction"].strip()
        input_text = row["input"].strip()
        output = row["output"].strip()

        if not instruction:
            stats["empty_instruction"] += 1
        if not input_text:
            stats["empty_input"] += 1
        if not output:
            stats["empty_output"] += 1
            add_example(stats["examples"], "empty_output", {"row": idx, "input": short(input_text)})
        if PLACEHOLDER_OUTPUT_RE.search(output):
            stats["placeholder_output"] += 1
            add_example(stats["examples"], "placeholder_output", {"row": idx, "output": output})

        full_text = "\n".join([instruction, input_text, output])
        if CONTROL_RE.search(full_text):
            stats["control_chars"] += 1
            add_example(stats["examples"], "control_chars", {"row": idx})
        if URL_RE.search(full_text):
            stats["url_or_web_ref"] += 1
            add_example(
                stats["examples"],
                "url_or_web_ref",
                {"row": idx, "input": short(input_text), "output": short(output)},
            )
        if MERGED_INSTRUCTION_RE.search(output):
            stats["merged_instruction_pattern"] += 1
            add_example(stats["examples"], "merged_instruction_pattern", {"row": idx, "output": short(output)})
        if LONG_DIGIT_RE.search(full_text):
            stats["long_digit_sequence"] += 1
            add_example(
                stats["examples"],
                "long_digit_sequence",
                {"row": idx, "input": short(input_text), "output": short(output)},
            )
        if len(output) <= 4:
            stats["short_output_chars_le_4"] += 1
            add_example(stats["examples"], "short_output", {"row": idx, "output": output})
        if len(input_text) > 2048:
            stats["overlong_input_chars_gt_2048"] += 1
        if len(output) > 512:
            stats["overlong_output_chars_gt_512"] += 1

        instruction_chars.append(len(instruction))
        input_chars.append(len(input_text))
        output_chars.append(len(output))
        turn_counts.append(len(TURN_RE.findall(input_text)))
        output_line_counts.append(output.count("\n") + 1 if output else 0)

        exact_sig = signature(instruction, input_text, output)
        pair_sig = signature(input_text, output)
        input_sig = signature(input_text)
        output_sig = signature(output)
        exact[exact_sig] += 1
        pairs[pair_sig] += 1
        inputs[input_sig] += 1
        outputs[output_sig] += 1
        exact_sigs.add(exact_sig)
        pair_sigs.add(pair_sig)
        input_sigs.add(input_sig)
        output_sigs.add(output_sig)

    stats["lengths"] = {
        "instruction_chars": numeric_summary(instruction_chars),
        "input_chars": numeric_summary(input_chars),
        "output_chars": numeric_summary(output_chars),
        "context_turns": numeric_summary(turn_counts),
        "output_lines": numeric_summary(output_line_counts),
    }
    stats["duplicates"] = {
        "exact_duplicate_extra_rows": sum(c - 1 for c in exact.values() if c > 1),
        "duplicate_input_output_pair_extra_rows": sum(c - 1 for c in pairs.values() if c > 1),
        "duplicate_input_extra_rows": sum(c - 1 for c in inputs.values() if c > 1),
        "duplicate_output_extra_rows": sum(c - 1 for c in outputs.values() if c > 1),
        "unique_inputs": len(inputs),
        "unique_outputs": len(outputs),
    }
    stats["_sets"] = {
        "exact": exact_sigs,
        "pair": pair_sigs,
        "input": input_sigs,
        "output": output_sigs,
    }
    return stats


def analyze_dua_split(path: Path, split: str, max_turns: int) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "path": str(path),
        "rows": 0,
        "bad_rows": 0,
        "labels": Counter(),
        "empty_fields": 0,
        "positive_rows": 0,
        "negative_rows": 0,
        "context_turns_gt_max_turns": 0,
        "short_positive_response_words_le_2": 0,
        "long_digit_sequence_positive": 0,
        "blank_field_rows": 0,
        "garbled_rows": 0,
        "low_info_positive_responses": 0,
        "examples": {},
    }

    field_counts: list[int] = []
    context_turns: list[int] = []
    total_turns_including_response: list[int] = []
    utterance_words: list[int] = []
    utterance_chars: list[int] = []
    response_words: list[int] = []
    response_chars: list[int] = []
    positive_response_words: list[int] = []
    positive_response_chars: list[int] = []
    exact = Counter()
    positive_outputs = Counter()
    positive_contexts = Counter()
    low_info_outputs = Counter()
    longest_utterances: list[tuple[int, int, str]] = []
    longest_responses: list[tuple[int, int, str]] = []

    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            row = line.rstrip("\n\r")
            exact[row] += 1
            parts = row.split("\t")
            stats["rows"] += 1
            field_counts.append(len(parts))
            if len(parts) < 3 or parts[0] not in {"0", "1"}:
                stats["bad_rows"] += 1
                add_example(stats["examples"], "bad_rows", {"row": idx, "value": short(row)})
                continue

            label = parts[0]
            turns = parts[1:-1]
            response = parts[-1]
            stats["labels"][label] += 1
            stats["positive_rows" if label == "1" else "negative_rows"] += 1

            if any(not x.strip() for x in parts):
                stats["empty_fields"] += 1
                stats["blank_field_rows"] += 1
                add_example(stats["examples"], "blank_field_rows", {"row": idx, "value": short(row)})
            if contains_garbled_text(row) or CONTROL_RE.search(row):
                stats["garbled_rows"] += 1
                add_example(stats["examples"], "garbled_rows", {"row": idx, "value": short(row)})
            if len(turns) > max_turns:
                stats["context_turns_gt_max_turns"] += 1

            context_turns.append(len(turns))
            total_turns_including_response.append(len(turns) + 1)
            for turn in turns:
                word_len = len(turn.split())
                char_len = len(normalize_reply(turn))
                utterance_words.append(word_len)
                utterance_chars.append(char_len)
                longest_utterances.append((char_len, idx, turn))
            rw = len(response.split())
            rc = len(normalize_reply(response))
            response_words.append(rw)
            response_chars.append(rc)
            longest_responses.append((rc, idx, response))

            if label == "1":
                positive_contexts[tuple(turns)] += 1
                positive_outputs[response] += 1
                positive_response_words.append(rw)
                positive_response_chars.append(rc)
                if rw <= 2:
                    stats["short_positive_response_words_le_2"] += 1
                    add_example(stats["examples"], "short_positive_response", {"row": idx, "response": response})
                if is_low_info_reply(response):
                    stats["low_info_positive_responses"] += 1
                    low_info_outputs[normalize_reply(response)] += 1
                    add_example(stats["examples"], "low_info_positive_response", {"row": idx, "response": response})
                if LONG_DIGIT_RE.search(response):
                    stats["long_digit_sequence_positive"] += 1
                    add_example(
                        stats["examples"],
                        "long_digit_sequence_positive",
                        {"row": idx, "response": short(response)},
                    )

    stats["labels"] = dict(stats["labels"])
    longest_utterances = sorted(longest_utterances, reverse=True)[:5]
    longest_responses = sorted(longest_responses, reverse=True)[:5]
    stats["lengths"] = {
        "field_count": numeric_summary(field_counts),
        "context_turns": numeric_summary(context_turns),
        "total_turns_including_response": numeric_summary(total_turns_including_response),
        "utterance_words": numeric_summary(utterance_words),
        "utterance_chars": numeric_summary(utterance_chars),
        "response_words": numeric_summary(response_words),
        "response_chars": numeric_summary(response_chars),
        "positive_response_words": numeric_summary(positive_response_words),
        "positive_response_chars": numeric_summary(positive_response_chars),
    }
    stats["turn_buckets"] = bucket_counter(
        context_turns,
        [
            ("1", 1, 1),
            ("2-3", 2, 3),
            ("4-5", 4, 5),
            ("6-10", 6, 10),
            ("11-20", 11, 20),
            (">20", 21, None),
        ],
    )
    stats["quality_ratios"] = {
        "blank_field_row_ratio": ratio(stats["blank_field_rows"], stats["rows"]),
        "garbled_row_ratio": ratio(stats["garbled_rows"], stats["rows"]),
        "long_digit_positive_ratio": ratio(stats["long_digit_sequence_positive"], stats["positive_rows"]),
        "short_positive_response_ratio": ratio(stats["short_positive_response_words_le_2"], stats["positive_rows"]),
        "low_info_positive_response_ratio": ratio(stats["low_info_positive_responses"], stats["positive_rows"]),
    }
    stats["extreme_examples"] = {
        "longest_utterances": [
            {"row": row_idx, "chars": char_len, "text": short(text, 180)}
            for char_len, row_idx, text in longest_utterances
        ],
        "longest_responses": [
            {"row": row_idx, "chars": char_len, "text": short(text, 180)}
            for char_len, row_idx, text in longest_responses
        ],
    }
    stats["high_frequency_outputs"] = {
        "top_positive_outputs": [
            {"response": response, "count": count}
            for response, count in positive_outputs.most_common(20)
        ],
        "top_low_info_outputs": [
            {"response": response, "count": count}
            for response, count in low_info_outputs.most_common(20)
        ],
    }
    stats["duplicates"] = {
        "exact_duplicate_extra_rows": sum(c - 1 for c in exact.values() if c > 1),
        "positive_duplicate_context_extra_rows": sum(c - 1 for c in positive_contexts.values() if c > 1),
        "positive_duplicate_output_extra_rows": sum(c - 1 for c in positive_outputs.values() if c > 1),
        "positive_unique_contexts": len(positive_contexts),
        "positive_unique_outputs": len(positive_outputs),
    }
    return stats


def strip_internal_sets(metrics: dict[str, Any]) -> dict[str, Any]:
    cleaned = json.loads(json.dumps(metrics, default=list, ensure_ascii=False))
    for split_stats in cleaned.get("alpaca", {}).values():
        split_stats.pop("_sets", None)
    return cleaned


def build_cross_split(alpaca_stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    names = list(alpaca_stats)
    cross: dict[str, Any] = {}
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            left_sets = alpaca_stats[left]["_sets"]
            right_sets = alpaca_stats[right]["_sets"]
            cross[f"{left}_vs_{right}"] = {
                "exact_overlap": len(left_sets["exact"] & right_sets["exact"]),
                "input_output_pair_overlap": len(left_sets["pair"] & right_sets["pair"]),
                "input_overlap": len(left_sets["input"] & right_sets["input"]),
                "output_overlap": len(left_sets["output"] & right_sets["output"]),
            }
    return cross


def fmt_summary(summary: dict[str, Any]) -> str:
    return (
        f"min={summary['min']}, mean={summary['mean']}, p50={summary['p50']}, "
        f"p95={summary['p95']}, p99={summary['p99']}, max={summary['max']}"
    )


def render_report(metrics: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# 电商客服数据探查与质量评估报告")
    lines.append("")
    lines.append("## 1. 任务定位")
    lines.append("")
    lines.append(
        "本项目将 DUA 格式的电商客服多轮对话数据转换为 Alpaca 指令微调格式，"
        "主任务是“根据多轮上下文生成下一句客服回复”。因此质量评估重点关注："
        "格式合法性、可训练样本量、上下文长度、回复质量、重复度、噪声与数据泄漏。"
    )
    lines.append("")

    if metrics.get("dua"):
        lines.append("## 2. 原始 DUA 数据探查")
        lines.append("")
        lines.append("### 2.1 轮数与长度深度指标")
        lines.append("")
        lines.append("| split | total turns incl. response | utterance chars | response chars | turn buckets |")
        lines.append("| --- | --- | --- | --- | --- |")
        for split, stat in metrics["dua"].items():
            lines.append(
                f"| {split} | {fmt_summary(stat['lengths']['total_turns_including_response'])} | "
                f"{fmt_summary(stat['lengths']['utterance_chars'])} | "
                f"{fmt_summary(stat['lengths']['response_chars'])} | "
                f"{stat['turn_buckets']} |"
            )
        lines.append("")
        lines.append("### 2.2 空白、乱码与低信息回复占比")
        lines.append("")
        lines.append("| split | blank rows | blank ratio | garbled rows | garbled ratio | low-info positive replies | low-info ratio |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for split, stat in metrics["dua"].items():
            ratios = stat["quality_ratios"]
            lines.append(
                f"| {split} | {stat['blank_field_rows']} | {ratios['blank_field_row_ratio']:.4%} | "
                f"{stat['garbled_rows']} | {ratios['garbled_row_ratio']:.4%} | "
                f"{stat['low_info_positive_responses']} | {ratios['low_info_positive_response_ratio']:.4%} |"
            )
        lines.append("")
        lines.append("### 2.3 高频低信息回复 Top 10")
        lines.append("")
        lines.append("| split | replies |")
        lines.append("| --- | --- |")
        for split, stat in metrics["dua"].items():
            top = stat["high_frequency_outputs"]["top_low_info_outputs"][:10]
            top_text = ", ".join(f"{item['response']}:{item['count']}" for item in top) or "无"
            lines.append(f"| {split} | {top_text} |")
        lines.append("")
        lines.append("| split | rows | bad rows | labels | positive rows | context turns | positive response words | duplicate rows |")
        lines.append("| --- | ---: | ---: | --- | ---: | --- | --- | ---: |")
        for split, stat in metrics["dua"].items():
            lines.append(
                f"| {split} | {stat['rows']} | {stat['bad_rows']} | {stat['labels']} | "
                f"{stat['positive_rows']} | {fmt_summary(stat['lengths']['context_turns'])} | "
                f"{fmt_summary(stat['lengths']['positive_response_words'])} | "
                f"{stat['duplicates']['exact_duplicate_extra_rows']} |"
            )
        lines.append("")

    lines.append("## 3. Alpaca 转换结果检查")
    lines.append("")
    lines.append("| split | rows | schema invalid | empty output | unique inputs | unique outputs | input chars | output chars |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for split, stat in metrics["alpaca"].items():
        lines.append(
            f"| {split} | {stat['rows']} | {stat['schema_invalid']} | {stat['empty_output']} | "
            f"{stat['duplicates']['unique_inputs']} | {stat['duplicates']['unique_outputs']} | "
            f"{fmt_summary(stat['lengths']['input_chars'])} | "
            f"{fmt_summary(stat['lengths']['output_chars'])} |"
        )
    lines.append("")

    lines.append("## 4. 主要质量问题")
    lines.append("")
    lines.append("| split | short output <=4 chars | long digit sequence | URL/web ref | merged instruction pattern | exact duplicate extra | pair duplicate extra |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for split, stat in metrics["alpaca"].items():
        lines.append(
            f"| {split} | {stat['short_output_chars_le_4']} | {stat['long_digit_sequence']} | "
            f"{stat['url_or_web_ref']} | {stat['merged_instruction_pattern']} | "
            f"{stat['duplicates']['exact_duplicate_extra_rows']} | "
            f"{stat['duplicates']['duplicate_input_output_pair_extra_rows']} |"
        )
    lines.append("")

    if metrics.get("cross_split"):
        lines.append("## 5. 跨数据集泄漏检查")
        lines.append("")
        lines.append("| comparison | exact overlap | input-output overlap | input overlap | output overlap |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for name, stat in metrics["cross_split"].items():
            lines.append(
                f"| {name} | {stat['exact_overlap']} | {stat['input_output_pair_overlap']} | "
                f"{stat['input_overlap']} | {stat['output_overlap']} |"
            )
        lines.append("")

    lines.append("## 6. 结论与处理建议")
    lines.append("")
    lines.append("1. 保留 `train/dev/test` 三份划分：train 用于训练，dev 用于调参与选 checkpoint，test 只用于最终评估。")
    lines.append("2. 主任务使用 `label=1` 正样本生成 Alpaca SFT 数据；负样本不进入生成式训练，可另存为 judge/质检任务。")
    lines.append("3. 对短回复、长数字串、重复样本做标记；是否删除要结合业务目标，客服话术重复本身不一定是错误。")
    lines.append("4. 对含长数字串的样本建议做脱敏，例如把订单号、商品 ID 替换成 `<ID>` 或 `<商品ID>`。")
    lines.append("5. 对超过上下文窗口的样本保留最后若干轮；当前转换脚本默认保留最后 10 轮，适合模拟真实客服“最近上下文更重要”的场景。")
    lines.append("6. 抽样人工复核 50-100 条，重点看 output 是否确实是自然客服回复、是否存在角色错乱和明显错误答案。")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze DUA and Alpaca-style dataset quality.")
    parser.add_argument("--alpaca-train", type=Path)
    parser.add_argument("--alpaca-dev", type=Path)
    parser.add_argument("--alpaca-test", type=Path)
    parser.add_argument("--dua-train", type=Path)
    parser.add_argument("--dua-dev", type=Path)
    parser.add_argument("--dua-test", type=Path)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=Path("quality_report"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics: dict[str, Any] = {"dua": {}, "alpaca": {}}

    for split, path in {
        "train": args.dua_train,
        "dev": args.dua_dev,
        "test": args.dua_test,
    }.items():
        if path:
            metrics["dua"][split] = analyze_dua_split(path, split, args.max_turns)

    for split, path in {
        "train": args.alpaca_train,
        "dev": args.alpaca_dev,
        "test": args.alpaca_test,
    }.items():
        if path:
            metrics["alpaca"][split] = analyze_alpaca_split(path, split)

    if metrics["alpaca"]:
        metrics["cross_split"] = build_cross_split(metrics["alpaca"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = render_report(metrics)
    (args.out_dir / "data_quality_report.md").write_text(report, encoding="utf-8")
    serializable = strip_internal_sets(metrics)
    (args.out_dir / "data_quality_metrics.json").write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {args.out_dir / 'data_quality_report.md'}")
    print(f"Wrote {args.out_dir / 'data_quality_metrics.json'}")


if __name__ == "__main__":
    main()
