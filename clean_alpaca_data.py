#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clean Alpaca-style e-commerce customer-service data with pandas."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Pattern

import pandas as pd


REQUIRED_COLUMNS = ["instruction", "input", "output"]
CJK_TEXT_RANGE = "一-龥"
CONTROL_CHARS = "".join(chr(code) for code in [*range(0, 9), 11, 12, *range(14, 32), 127])
FULL_WIDTH_SPACE = chr(0x3000)
PERSON_LABELS = {"PER", "PERSON", "NR"}
LOCATION_LABELS = {"LOC", "LOCATION", "GPE", "NS"}
NER_REPLACEMENTS = {
    **{label: "<姓名>" for label in PERSON_LABELS},
    **{label: "<地址>" for label in LOCATION_LABELS},
}
PLACEHOLDER_RE = re.compile(r"^\s*(?:n/?a|none|null|no\s*output|<no\s*output>|无|无输出)\s*$", re.I)
CONTROL_RE = re.compile("[" + re.escape(CONTROL_CHARS) + "]")
HTML_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s+[^>\n]{0,80})?>")
MULTISPACE_RE = re.compile(r"[ \t\r\f\v]+")
EMPTY_TURN_RE = re.compile(r"(?:^|\n)第\d+轮：(?:End|end|END)\s*(?=\n|$)")
CONTEXT_NAME_RE = re.compile(
    rf"(?:我是|我叫|姓名是|名字叫|收件人是|收件人叫|联系人是|买家叫|客户叫)"
    rf"(?P<entity>[{CJK_TEXT_RANGE}]{{2,4}})"
)
CONTEXT_ADDRESS_RE = re.compile(
    rf"(?:地址是|地址在|收货到|寄到|发到|送到|住在|位于|商家在|门店在)"
    rf"(?P<entity>[{CJK_TEXT_RANGE}0-9A-Za-z\-]{{2,}}"
    rf"(?:省|市|区|县|镇|街道|路|街|巷|号|栋|单元|室|楼)"
    rf"[{CJK_TEXT_RANGE}0-9A-Za-z\-]{{0,40}})"
)


@dataclass(frozen=True)
class SensitiveRule:
    name: str
    method: str
    description: str
    pattern: Pattern[str]
    replacement: str


@dataclass(frozen=True)
class EntitySpan:
    start: int
    end: int
    label: str
    text: str
    source: str
    score: float | None = None


SENSITIVE_RULES: tuple[SensitiveRule, ...] = (
    SensitiveRule(
        name="id_card",
        method="regex",
        description="18 位大陆身份证号，要求左右不能继续连接数字。",
        pattern=re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
        replacement="<身份证号>",
    ),
    SensitiveRule(
        name="phone",
        method="regex",
        description="大陆手机号，1 开头且第二位为 3-9。",
        pattern=re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
        replacement="<手机号>",
    ),
    SensitiveRule(
        name="landline",
        method="regex",
        description="固定电话或区号电话。",
        pattern=re.compile(r"(?<!\d)0\d{2,3}-?\d{7,8}(?!\d)"),
        replacement="<电话>",
    ),
    SensitiveRule(
        name="email",
        method="regex",
        description="邮箱地址。",
        pattern=re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        replacement="<邮箱>",
    ),
    SensitiveRule(
        name="url",
        method="regex",
        description="http/https/www 链接。",
        pattern=re.compile(r"https?://\S+|www\.\S+", re.I),
        replacement="<链接>",
    ),
    SensitiveRule(
        name="account",
        method="field_regex",
        description="显式微信、VX、QQ 字段后的账号串。",
        pattern=re.compile(r"(微信号?|VX|vx|QQ|qq)[：:\s]*[A-Za-z0-9_-]{5,}"),
        replacement=r"\1：<账号>",
    ),
    SensitiveRule(
        name="name_field",
        method="field_regex",
        description="显式姓名字段，如收件人、联系人、买家姓名等。避免泛化识别人名以降低误杀。",
        pattern=re.compile(rf"(收件人|联系人|姓名|买家姓名|客户姓名|顾客姓名)[：:\s]*[{CJK_TEXT_RANGE}A-Za-z]{{1,8}}"),
        replacement=r"\1：<姓名>",
    ),
    SensitiveRule(
        name="address_field",
        method="field_regex",
        description="显式地址字段后的地址片段，如收货地址、退货地址、商家地址。",
        pattern=re.compile(
            r"(收货地址|商家地址|门店地址|发货地址|退货地址|寄回地址|联系地址|地址)[：:\s]*"
            r"[^\n，。；;]{3,100}"
        ),
        replacement=r"\1：<地址>",
    ),
    SensitiveRule(
        name="address_like",
        method="regex",
        description="明显省市区县 + 路街巷号楼室结构的地址片段。",
        pattern=re.compile(
            rf"[{CJK_TEXT_RANGE}]{{2,}}(?:省|自治区|市)"
            rf"[{CJK_TEXT_RANGE}]{{1,}}(?:市|区|县)"
            r"[^\n，。；;]{0,50}(?:路|街|巷|号|栋|单元|室|楼)"
        ),
        replacement="<地址>",
    ),
    SensitiveRule(
        name="long_digit_id",
        method="regex",
        description="8 位及以上连续数字，覆盖订单号、商品 ID、物流号等无法稳定区分的编号。",
        pattern=re.compile(r"(?<!\d)\d{8,}(?!\d)"),
        replacement="<ID>",
    ),
)

EntityRecognizer = Any


def normalize_ner_label(label: str) -> str:
    label = label.upper().strip()
    if "-" in label:
        label = label.rsplit("-", 1)[-1]
    return label


def is_valid_ner_span(span: EntitySpan) -> bool:
    if span.start < 0 or span.end <= span.start:
        return False
    if "<" in span.text or ">" in span.text:
        return False
    if span.label in PERSON_LABELS:
        return bool(re.fullmatch(rf"[{CJK_TEXT_RANGE}A-Za-z·]{{2,8}}", span.text))
    if span.label in LOCATION_LABELS:
        return 2 <= len(span.text) <= 80
    return False


def apply_ner_spans(text: str, spans: list[EntitySpan], counters: Counter[str]) -> str:
    valid_spans = [span for span in spans if span.label in NER_REPLACEMENTS and is_valid_ner_span(span)]
    if not valid_spans:
        return text

    selected: list[EntitySpan] = []
    occupied: list[tuple[int, int]] = []
    for span in sorted(valid_spans, key=lambda item: (item.start, -(item.end - item.start))):
        if any(not (span.end <= start or span.start >= end) for start, end in occupied):
            continue
        selected.append(span)
        occupied.append((span.start, span.end))

    for span in sorted(selected, key=lambda item: item.start, reverse=True):
        replacement = NER_REPLACEMENTS[span.label]
        text = text[: span.start] + replacement + text[span.end :]
        counters[f"ner_{span.source}_{span.label.lower()}"] += 1
    return text


def build_entity_recognizer(
    enable_ner: bool,
    ner_backend: str,
    ner_model: Path | None,
    ner_score_threshold: float,
) -> EntityRecognizer | None:
    if not enable_ner:
        return None
    if ner_backend == "heuristic":
        return HeuristicEntityRecognizer()
    if ner_backend == "transformers":
        if ner_model is None:
            raise ValueError("--ner-model is required when --ner-backend transformers is used.")
        return TransformersEntityRecognizer(ner_model, ner_score_threshold)
    raise ValueError(f"Unsupported NER backend: {ner_backend}")


def ner_manifest(entity_recognizer: EntityRecognizer | None) -> dict[str, Any]:
    if entity_recognizer is None:
        return {
            "enabled": False,
            "backend": "none",
            "description": "未启用 NER，当前只使用可审计正则/显式字段规则。",
            "labels": {},
        }
    return {
        "enabled": True,
        "backend": entity_recognizer.name,
        "description": (
            "规则脱敏先执行，NER 只补充识别规则可能漏掉的人名和地点实体。"
            "NER 不处理手机号、身份证、订单号等结构化隐私。"
        ),
        "labels": NER_REPLACEMENTS,
    }


class HeuristicEntityRecognizer:
    """Conservative local recognizer for explicit person/address contexts.

    This is not a statistical NER model. It is a no-dependency fallback that
    catches natural-language expressions such as "我叫张三" or "寄到北京市...".
    For stronger NER, use the transformers backend with a local model path.
    """

    name = "heuristic"

    def __call__(self, text: str) -> list[EntitySpan]:
        spans: list[EntitySpan] = []
        for match in CONTEXT_NAME_RE.finditer(text):
            start, end = match.span("entity")
            spans.append(EntitySpan(start, end, "PER", match.group("entity"), self.name))
        for match in CONTEXT_ADDRESS_RE.finditer(text):
            start, end = match.span("entity")
            spans.append(EntitySpan(start, end, "LOC", match.group("entity"), self.name))
        return spans


class TransformersEntityRecognizer:
    """Local HuggingFace token-classification NER backend.

    The model must already exist on disk. This class intentionally does not
    download anything from the internet.
    """

    name = "transformers"

    def __init__(self, model_path: Path, score_threshold: float) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"NER model path does not exist: {model_path}")
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError(
                "transformers is not installed. Install it locally or use "
                "--ner-backend heuristic."
            ) from exc

        self.score_threshold = score_threshold
        try:
            self.pipeline = pipeline(
                "token-classification",
                model=str(model_path),
                tokenizer=str(model_path),
                aggregation_strategy="simple",
                device=-1,
                model_kwargs={"local_files_only": True},
            )
        except TypeError:
            self.pipeline = pipeline(
                "ner",
                model=str(model_path),
                tokenizer=str(model_path),
                aggregation_strategy="simple",
                device=-1,
            )

    def __call__(self, text: str) -> list[EntitySpan]:
        spans: list[EntitySpan] = []
        for item in self.pipeline(text):
            score = float(item.get("score", 1.0))
            if score < self.score_threshold:
                continue
            start = int(item.get("start", -1))
            end = int(item.get("end", -1))
            if start < 0 or end <= start:
                continue
            raw_label = str(item.get("entity_group") or item.get("entity") or "")
            label = normalize_ner_label(raw_label)
            spans.append(EntitySpan(start, end, label, text[start:end], self.name, score))
        return spans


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
    text = text.replace(FULL_WIDTH_SPACE, " ")
    text = MULTISPACE_RE.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def desensitize_text(
    text: str,
    counters: Counter[str],
    entity_recognizer: EntityRecognizer | None = None,
) -> str:
    for rule in SENSITIVE_RULES:
        text, n = rule.pattern.subn(rule.replacement, text)
        if n:
            counters[rule.name] += n
    if entity_recognizer is not None:
        text = apply_ner_spans(text, entity_recognizer(text), counters)
    return text


def sensitive_rule_manifest() -> list[dict[str, str]]:
    return [
        {
            "name": rule.name,
            "method": rule.method,
            "replacement": rule.replacement,
            "description": rule.description,
        }
        for rule in SENSITIVE_RULES
    ]


def clean_frame(
    df: pd.DataFrame,
    split: str,
    drop_short_output: bool,
    entity_recognizer: EntityRecognizer | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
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
        recognizer_for_col = entity_recognizer if col in {"input", "output"} else None
        df[col] = df[col].map(
            lambda value, recognizer=recognizer_for_col: desensitize_text(
                value,
                sensitive_counts,
                recognizer,
            )
        )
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


def render_report(
    split_reports: dict[str, dict[str, Any]],
    cross_report: dict[str, int],
    ner_config: dict[str, Any],
) -> str:
    lines = [
        "# 步骤二：自动化清洗、去重、去噪与隐私脱敏报告",
        "",
        "## 清洗策略",
        "",
        "1. 校验 Alpaca 三字段：`instruction/input/output`。",
        "2. 删除空字段、占位输出和完全重复样本。",
        "3. 使用可审计规则表在本地完成隐私脱敏：手机号、电话、身份证、邮箱、链接、微信/QQ、姓名字段、地址字段、长订单号/商品 ID。",
        "4. 可选启用本地 NER 补充识别。规则先执行，NER 只补充人名和地点实体，不替代结构化隐私规则。",
        "5. 保留客服场景中可能合理的短回复，但统计其数量；如需删除可加 `--drop-short-output`。",
        "6. 保留 test 优先，其次 dev，从 train 中删除与 dev/test 完全相同的 input-output，降低数据泄漏。",
        "",
        "## 脱敏规则定义",
        "",
        "| rule | method | replacement | description |",
        "| --- | --- | --- | --- |",
    ]

    for rule in sensitive_rule_manifest():
        lines.append(
            f"| {rule['name']} | {rule['method']} | `{rule['replacement']}` | {rule['description']} |"
        )

    lines.extend(
        [
            "",
            "## NER 补充识别配置",
            "",
            f"- enabled: `{ner_config['enabled']}`",
            f"- backend: `{ner_config['backend']}`",
            f"- description: {ner_config['description']}",
            f"- labels: `{json.dumps(ner_config['labels'], ensure_ascii=False)}`",
            "",
        "## 分 split 清洗结果",
        "",
        "| split | input rows | output rows before cross split | final rows | exact duplicates removed | IO duplicates removed | short output <=4 | unique inputs | unique outputs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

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
    parser.add_argument(
        "--enable-ner",
        action="store_true",
        help="Enable local NER as a supplementary desensitization layer after rules.",
    )
    parser.add_argument(
        "--ner-backend",
        choices=["heuristic", "transformers"],
        default="heuristic",
        help="NER backend. heuristic has no dependency; transformers requires a local model path.",
    )
    parser.add_argument(
        "--ner-model",
        type=Path,
        help="Local HuggingFace token-classification model directory for --ner-backend transformers.",
    )
    parser.add_argument(
        "--ner-score-threshold",
        type=float,
        default=0.85,
        help="Minimum confidence for transformers NER spans.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    entity_recognizer = build_entity_recognizer(
        enable_ner=args.enable_ner,
        ner_backend=args.ner_backend,
        ner_model=args.ner_model,
        ner_score_threshold=args.ner_score_threshold,
    )

    frames = {
        "train": read_alpaca(args.train),
        "dev": read_alpaca(args.dev),
        "test": read_alpaca(args.test),
    }

    reports: dict[str, dict[str, Any]] = {}
    for split in ["train", "dev", "test"]:
        frames[split], reports[split] = clean_frame(
            frames[split],
            split,
            args.drop_short_output,
            entity_recognizer,
        )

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
        "desensitization_rules": sensitive_rule_manifest(),
        "ner_config": ner_manifest(entity_recognizer),
        "output_dir": str(args.out_dir),
        "output_format": args.format,
    }
    (args.out_dir / "cleaning_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "cleaning_report.md").write_text(
        render_report(reports, cross_report, ner_manifest(entity_recognizer)),
        encoding="utf-8",
    )

    print(f"Wrote cleaned data to {args.out_dir}")
    print(f"Wrote {args.out_dir / 'cleaning_report.md'}")
    print(f"Wrote {args.out_dir / 'cleaning_metrics.json'}")


if __name__ == "__main__":
    main()
