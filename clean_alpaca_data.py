#!/usr/bin/env python3
"""Clean Alpaca-style e-commerce customer-service data with pandas."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED_COLUMNS = ["instruction", "input", "output"]
PLACEHOLDER_RE = re.compile(r"^\s*(?:n/?a|none|null|no\s*output|<no\s*output>|无|无输出)\s*$", re.I)
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
HTML_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s+[^>\n]{0,80})?>")
MULTISPACE_RE = re.compile(r"[ \t\r\f\v]+")
EMPTY_TURN_RE = re.compile(r"(?:^|\n)第\d+轮：(?:End|end|END)\s*(?=\n|$)")


SENSITIVE_PATTERNS = [
    ("id_card", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "<身份证号>"),
    ("phone", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "<手机号>"),
    ("landline", re.compile(r"(?<!\d)0\d{2,3}-?\d{7,8}(?!\d)"), "<电话>"),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<邮箱>"),
    ("url", re.compile(r"https?://\S+|www\.\S+", re.I), "<链接>"),
    (
        "account",
        re.compile(r"(微信号?|VX|vx|QQ|qq)[：:\s]*[A-Za-z0-9_-]{5,}"),
        r"\1：<账号>",
    ),
    (
        "name_field",
        re.compile(r"(收件人|联系人|姓名|买家姓名|客户姓名|顾客姓名)[：:\s]*[\u4e00-\u9fa5A-Za-z]{1,8}"),
        r"\1：<姓名>",
    ),
    (
        "address_field",
        re.compile(
            r"(收货地址|商家地址|门店地址|发货地址|退货地址|寄回地址|联系地址|地址)[：:\s]*"
            r"[^\n，。；;]{3,100}"
        ),
        r"\1：<地址>",
    ),
    (
        "address_like",
        re.compile(
            r"[\u4e00-\u9fa5]{2,}(?:省|自治区|市)"
            r"[\u4e00-\u9fa5]{1,}(?:市|区|县)"
            r"[^\n，。；;]{0,50}(?:路|街|巷|号|栋|单元|室|楼)"
        ),
        "<地址>",
    ),
    ("long_digit_id", re.compile(r"(?<!\d)\d{8,}(?!\d)"), "<ID>"),
]


def read_alpaca(path: Path) -> pd.DataFrame:
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    return pd.read_json(path)


def write_alpaca(df: pd.DataFrame, path: Path, output_format: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    records = df[REQUIRED_COLUMNS].to_dict(orient="records")
    if output_format == "jsonl":
        with path.open("w", encoding="utf-8") as f:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_text(value: Any) -> str:
    text = "" if pd.isna(value) else str(value)
    text = CONTROL_RE.sub("", text)
    text = HTML_RE.sub("", text)
    text = EMPTY_TURN_RE.sub("", text)
    text = text.replace("\u3000", " ")
    text = MULTISPACE_RE.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def desensitize_text(text: str, counters: Counter[str]) -> str:
    for name, pattern, replacement in SENSITIVE_PATTERNS:
        text, n = pattern.subn(replacement, text)
        if n:
            counters[name] += n
    return text


def clean_frame(df: pd.DataFrame, split: str, drop_short_output: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    report: dict[str, Any] = {"split": split, "input_rows": int(len(df))}

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"{split} is missing required columns: {missing_cols}")

    extra_cols = [col for col in df.columns if col not in REQUIRED_COLUMNS]
    if extra_cols:
        df = df[REQUIRED_COLUMNS].copy()

    before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    report["drop_null_fields"] = int(before - len(df))

    for col in REQUIRED_COLUMNS:
        df[col] = df[col].map(normalize_text)

    before = len(df)
    non_empty = (df["instruction"] != "") & (df["input"] != "") & (df["output"] != "")
    df = df[non_empty].copy()
    report["drop_empty_fields"] = int(before - len(df))

    before = len(df)
    df = df[~df["output"].str.match(PLACEHOLDER_RE, na=False)].copy()
    report["drop_placeholder_output"] = int(before - len(df))

    sensitive_counts: Counter[str] = Counter()
    for col in REQUIRED_COLUMNS:
        df[col] = df[col].map(lambda value: desensitize_text(value, sensitive_counts))
        df[col] = df[col].map(normalize_text)
    report["sensitive_replacements"] = dict(sensitive_counts)

    before = len(df)
    non_empty = (df["instruction"] != "") & (df["input"] != "") & (df["output"] != "")
    df = df[non_empty].copy()
    report["drop_empty_after_desensitize"] = int(before - len(df))

    if drop_short_output:
        before = len(df)
        df = df[df["output"].str.len() > 1].copy()
        report["drop_short_output_len_le_1"] = int(before - len(df))
    else:
        report["marked_short_output_len_le_1"] = int((df["output"].str.len() <= 1).sum())

    before = len(df)
    df = df.drop_duplicates(subset=REQUIRED_COLUMNS, keep="first").copy()
    report["drop_exact_duplicates"] = int(before - len(df))

    before = len(df)
    df = df.drop_duplicates(subset=["input", "output"], keep="first").copy()
    report["drop_input_output_duplicates"] = int(before - len(df))

    report["output_rows_before_cross_split"] = int(len(df))
    report["unique_inputs"] = int(df["input"].nunique())
    report["unique_outputs"] = int(df["output"].nunique())
    report["short_output_len_le_4"] = int((df["output"].str.len() <= 4).sum())
    report["long_input_len_gt_2048"] = int((df["input"].str.len() > 2048).sum())
    report["long_output_len_gt_512"] = int((df["output"].str.len() > 512).sum())
    return df.reset_index(drop=True), report


def remove_cross_split_leakage(
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Preserve test first, then dev, and remove overlaps from earlier training splits."""

    test_pairs = set(map(tuple, test[["input", "output"]].to_numpy()))
    dev_pairs = set(map(tuple, dev[["input", "output"]].to_numpy()))

    before_dev = len(dev)
    dev = dev[~dev[["input", "output"]].apply(tuple, axis=1).isin(test_pairs)].copy()

    eval_pairs = test_pairs | set(map(tuple, dev[["input", "output"]].to_numpy()))
    before_train = len(train)
    train = train[~train[["input", "output"]].apply(tuple, axis=1).isin(eval_pairs)].copy()

    return (
        train.reset_index(drop=True),
        dev.reset_index(drop=True),
        test.reset_index(drop=True),
        {
            "drop_dev_overlapping_test": int(before_dev - len(dev)),
            "drop_train_overlapping_dev_or_test": int(before_train - len(train)),
        },
    )


def render_report(split_reports: dict[str, dict[str, Any]], cross_report: dict[str, int]) -> str:
    lines = [
        "# 步骤二：自动化清洗、去重、去噪与隐私脱敏报告",
        "",
        "## 清洗策略",
        "",
        "1. 校验 Alpaca 三字段：`instruction/input/output`。",
        "2. 删除空字段、占位输出和完全重复样本。",
        "3. 使用正则在本地完成隐私脱敏：手机号、电话、身份证、邮箱、链接、微信/QQ、姓名字段、地址字段、长订单号/商品 ID。",
        "4. 保留客服场景中可能合理的短回复，但统计其数量；如需删除可加 `--drop-short-output`。",
        "5. 保留 test 优先，其次 dev，从 train 中删除与 dev/test 完全相同的 input-output，降低数据泄漏。",
        "",
        "## 分 split 清洗结果",
        "",
        "| split | input rows | output rows before cross split | final rows | exact duplicates removed | IO duplicates removed | short output <=4 | unique inputs | unique outputs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for split in ["train", "dev", "test"]:
        stat = split_reports[split]
        lines.append(
            f"| {split} | {stat['input_rows']} | {stat['output_rows_before_cross_split']} | "
            f"{stat['final_rows']} | {stat['drop_exact_duplicates']} | "
            f"{stat['drop_input_output_duplicates']} | {stat['short_output_len_le_4']} | "
            f"{stat['unique_inputs']} | {stat['unique_outputs']} |"
        )

    lines.extend(
        [
            "",
            "## 跨 split 泄漏处理",
            "",
            f"- dev 中与 test 重复的 input-output：删除 {cross_report['drop_dev_overlapping_test']} 条。",
            f"- train 中与 dev/test 重复的 input-output：删除 {cross_report['drop_train_overlapping_dev_or_test']} 条。",
            "",
            "## 脱敏替换统计",
            "",
        ]
    )

    all_keys = sorted(
        {
            key
            for stat in split_reports.values()
            for key in stat.get("sensitive_replacements", {}).keys()
        }
    )
    lines.append("| type | train | dev | test |")
    lines.append("| --- | ---: | ---: | ---: |")
    for key in all_keys:
        lines.append(
            f"| {key} | "
            f"{split_reports['train'].get('sensitive_replacements', {}).get(key, 0)} | "
            f"{split_reports['dev'].get('sensitive_replacements', {}).get(key, 0)} | "
            f"{split_reports['test'].get('sensitive_replacements', {}).get(key, 0)} |"
        )

    lines.extend(
        [
            "",
            "## 说明",
            "",
            "- 短客服回复如“好的”“嗯嗯”在业务中可能有效，默认不删除，只做统计。",
            "- 长数字串统一脱敏为 `<ID>`，可覆盖订单号、商品 ID、物流号等无法可靠区分的编号。",
            "- 地址和姓名采用保守规则，只处理显式字段或明显地址片段，避免误删普通对话内容。",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean Alpaca-style customer-service data locally.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("cleaned"))
    parser.add_argument("--format", choices=["json", "jsonl"], default="json")
    parser.add_argument(
        "--drop-short-output",
        action="store_true",
        help="Drop outputs with length <= 1. Default keeps short customer-service replies.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    frames = {
        "train": read_alpaca(args.train),
        "dev": read_alpaca(args.dev),
        "test": read_alpaca(args.test),
    }

    reports: dict[str, dict[str, Any]] = {}
    for split in ["train", "dev", "test"]:
        frames[split], reports[split] = clean_frame(frames[split], split, args.drop_short_output)

    frames["train"], frames["dev"], frames["test"], cross_report = remove_cross_split_leakage(
        frames["train"], frames["dev"], frames["test"]
    )

    for split in ["train", "dev", "test"]:
        reports[split]["final_rows"] = int(len(frames[split]))
        out_path = args.out_dir / f"ecommerce_{split}_alpaca_cleaned.{args.format}"
        write_alpaca(frames[split], out_path, args.format)

    metrics = {
        "split_reports": reports,
        "cross_split": cross_report,
        "output_dir": str(args.out_dir),
        "output_format": args.format,
    }
    (args.out_dir / "cleaning_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "cleaning_report.md").write_text(
        render_report(reports, cross_report),
        encoding="utf-8",
    )

    print(f"Wrote cleaned data to {args.out_dir}")
    print(f"Wrote {args.out_dir / 'cleaning_report.md'}")
    print(f"Wrote {args.out_dir / 'cleaning_metrics.json'}")


if __name__ == "__main__":
    main()
