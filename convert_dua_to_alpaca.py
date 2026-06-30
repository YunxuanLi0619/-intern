#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert DeepUtteranceAggregation TSV data to Alpaca-style SFT data."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, TextIO


GENERATE_INSTRUCTION = (
    "你是电商客服助手。请根据下面的多轮对话上下文，生成下一句自然、准确、礼貌的客服回复。"
)

JUDGE_INSTRUCTION = (
    "你是电商客服质检助手。请判断候选回复是否适合作为给定多轮对话上下文的下一句。"
)


def collapse_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def normalize_text(text: str, detokenize_zh: bool) -> str:
    text = collapse_spaces(text)
    if detokenize_zh:
        text = "".join(text.split(" "))
    return text


def format_context(turns: Iterable[str], detokenize_zh: bool) -> str:
    lines = []
    for idx, turn in enumerate(turns, 1):
        turn = normalize_text(turn, detokenize_zh)
        if not turn or turn.lower() == "end":
            continue
        lines.append(f"第{idx}轮：{turn}")
    return "\n".join(lines)


def iter_dua_rows(
    input_path: Path,
    task: str,
    max_turns: int | None,
    detokenize_zh: bool,
) -> Iterable[dict[str, str]]:
    with input_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            parts = line.rstrip("\n\r").split("\t")
            if len(parts) < 3:
                continue

            label, turns, response = parts[0], parts[1:-1], parts[-1]
            if label not in {"0", "1"}:
                continue
            if max_turns is not None and max_turns > 0:
                turns = turns[-max_turns:]

            context = format_context(turns, detokenize_zh)
            response = normalize_text(response, detokenize_zh)
            if not context or not response:
                continue

            if task == "generate":
                if label != "1":
                    continue
                yield {
                    "instruction": GENERATE_INSTRUCTION,
                    "input": f"对话上下文：\n{context}",
                    "output": response,
                }
            else:
                answer = "适合" if label == "1" else "不适合"
                yield {
                    "instruction": JUDGE_INSTRUCTION,
                    "input": (
                        f"对话上下文：\n{context}\n\n"
                        f"候选回复：\n{response}\n\n"
                        "请只回答“适合”或“不适合”。"
                    ),
                    "output": answer,
                }


def write_json(rows: Iterable[dict[str, str]], output: TextIO, limit: int | None) -> int:
    output.write("[\n")
    count = 0
    for row in rows:
        if limit is not None and count >= limit:
            break
        if count:
            output.write(",\n")
        output.write(json.dumps(row, ensure_ascii=False, indent=2))
        count += 1
    output.write("\n]\n")
    return count


def write_jsonl(rows: Iterable[dict[str, str]], output: TextIO, limit: int | None) -> int:
    count = 0
    for row in rows:
        if limit is not None and count >= limit:
            break
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
        count += 1
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert DUA TSV files to Alpaca instruction/input/output format."
    )
    parser.add_argument("--input", required=True, type=Path, help="DUA TSV input file")
    parser.add_argument("--output", required=True, type=Path, help="Output JSON/JSONL file")
    parser.add_argument(
        "--task",
        choices=["generate", "judge"],
        default="generate",
        help="generate uses positive rows as response-generation SFT data; judge keeps labels.",
    )
    parser.add_argument(
        "--format",
        choices=["json", "jsonl"],
        default="json",
        help="AlpacaDataCleaned uses JSON; JSONL is convenient for streaming training.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=10,
        help="Keep only the last N context turns; use 0 to keep all turns.",
    )
    parser.add_argument(
        "--detokenize-zh",
        action="store_true",
        help="Remove spaces inserted by Chinese word segmentation.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Write only the first N rows")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_turns = None if args.max_turns == 0 else args.max_turns
    rows = iter_dua_rows(args.input, args.task, max_turns, args.detokenize_zh)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        if args.format == "json":
            count = write_json(rows, out, args.limit)
        else:
            count = write_jsonl(rows, out, args.limit)
    print(f"Wrote {count} rows to {args.output}")


if __name__ == "__main__":
    main()
