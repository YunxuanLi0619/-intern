# 第一周任务：电商客服指令微调数据清洗与构造

本项目完成“抖音电商客服场景指令微调数据清洗与构造流水线”的第一周任务。目标是将公开电商客服多轮对话数据在本地离线环境中完成数据探查、格式转换、清洗去重、隐私脱敏、格式严格对齐，并产出可用于后续 SFT 的 `instruction/input/output` 数据。

本项目只做数据工程处理，不训练 Alpaca 模型，也不训练任何大模型。AlpacaDataCleaned 仅作为数据 schema 和清洗思想参考。

## 目录结构

```text
.
├── E-commerce dataset/              # 原始 DUA 格式数据
├── converted/                       # DUA -> Alpaca 格式后的中间数据
├── cleaned/                         # 清洗、去重、脱敏后的 Alpaca 数据
├── cleaned_quality_report/          # 清洗后质量评估
├── converted_samples/               # generate/judge 两类格式样例
├── final_instruction_data/          # 最终 SFT 指令数据 JSON/JSONL
├── quality_report/                  # 原始与转换后数据质量评估
├── 报告/                            # LaTeX 源文件与 PDF 项目报告
├── analyze_data_quality.py          # 数据探查与质量评估
├── convert_dua_to_alpaca.py         # 原始 DUA 转 Alpaca 格式
├── clean_alpaca_data.py             # 清洗、去重、去噪、规则 + NER 脱敏
├── build_instruction_data.py        # 严格 instruction/input/output 对齐
└── generate_latex_report.py         # 生成中文 LaTeX 项目报告
```

## 核心流程

1. 数据探查与质量评估  
   输出：`quality_report/data_quality_report.md`、`quality_report/data_quality_metrics.json`

2. DUA 转 Alpaca 风格格式  
   输出：`converted/ecommerce_train_alpaca.json`、`converted/ecommerce_dev_alpaca.json`、`converted/ecommerce_test_alpaca.json`

3. 自动化清洗、去重、去噪与隐私脱敏  
   输出：`cleaned/` 下三份清洗数据，以及 `cleaned/cleaning_report.md`、`cleaned/cleaning_metrics.json`

4. 严格 instruction/input/output 格式对齐  
   输出：`final_instruction_data/` 下 JSON 与 JSONL 两种版本，以及格式对齐报告。

5. LaTeX 项目报告  
   输出：`报告/ecommerce_data_pipeline_report.tex`、`报告/ecommerce_data_pipeline_report.pdf`

## 最终数据规模

最终 SFT 数据位于 `final_instruction_data/`：

| split | 样本数 |
| --- | ---: |
| train | 352,724 |
| dev | 4,715 |
| test | 961 |

最终数据格式：

```json
{
  "instruction": "你是专业的电商客服助手。请根据给定的多轮对话上下文，生成下一句自然、准确、礼貌且符合电商客服场景的回复。",
  "input": "对话上下文：\n第1轮：...\n第2轮：...",
  "output": "客服下一句自然回复"
}
```

## 质量复检结果

最终 `train/dev/test` 复检结果：

- schema invalid = 0
- empty input = 0
- empty output = 0
- exact duplicate = 0
- input-output duplicate = 0
- train/dev/test input-output overlap = 0

## 隐私脱敏策略

`clean_alpaca_data.py` 使用“规则优先 + 本地 NER 补充”的混合脱敏方案：

- 规则/显式字段：手机号、固定电话、身份证号、邮箱、URL、微信/QQ、订单号、商品 ID、物流号、显式姓名字段、显式地址字段。
- NER 补充识别：在规则脱敏后补充识别人名和地点类实体。
- 全过程本地执行，不调用外部 API，不上传原始数据。

当前清洗报告中的 NER 补充统计：

| split | NER 补充人名 | NER 补充地点 |
| --- | ---: | ---: |
| train | 9,779 | 621 |
| dev | 116 | 5 |
| test | 17 | 2 |

## 主要运行命令

```bash
python3 analyze_data_quality.py \
  --dua-train 'E-commerce dataset/train.txt' \
  --dua-dev 'E-commerce dataset/dev.txt' \
  --dua-test 'E-commerce dataset/test.txt' \
  --alpaca-train converted/ecommerce_train_alpaca.json \
  --alpaca-dev converted/ecommerce_dev_alpaca.json \
  --alpaca-test converted/ecommerce_test_alpaca.json \
  --out-dir quality_report

python3 clean_alpaca_data.py \
  --train converted/ecommerce_train_alpaca.json \
  --dev converted/ecommerce_dev_alpaca.json \
  --test converted/ecommerce_test_alpaca.json \
  --out-dir cleaned \
  --format json \
  --enable-ner \
  --ner-backend heuristic

python3 build_instruction_data.py \
  --train cleaned/ecommerce_train_alpaca_cleaned.json \
  --dev cleaned/ecommerce_dev_alpaca_cleaned.json \
  --test cleaned/ecommerce_test_alpaca_cleaned.json \
  --out-dir final_instruction_data \
  --max-turns 6 \
  --tail-keep 2 \
  --sample-size 10 \
  --seed 42

python3 generate_latex_report.py --root . --out-dir '报告'
tectonic '报告/ecommerce_data_pipeline_report.tex' --outdir '报告'
```

## 最终报告

项目报告位于：

- `报告/ecommerce_data_pipeline_report.tex`
- `报告/ecommerce_data_pipeline_report.pdf`

报告内容包括数据流转流程、质量探查指标、清洗规则、规则 + NER 脱敏说明、清洗前后对比、截断前后样例、原始/转换/最终样例和结论。

## Git LFS

以下大文件使用 Git LFS 管理：

- `E-commerce dataset/train.txt`
- `converted/ecommerce_train_alpaca.json`
- `cleaned/ecommerce_train_alpaca_cleaned.json`
- `final_instruction_data/ecommerce_train_instruction.json`
- `final_instruction_data/ecommerce_train_instruction.jsonl`
