# 第一周任务提交说明

项目名称：抖音电商客服场景指令微调数据清洗与构造流水线

本提交完成从公开电商客服对话数据到标准 instruction/input/output 指令微调数据的本地离线处理流程。项目参考 AlpacaDataCleaned 的数据格式和清洗思想，但不使用 Alpaca 模型，也不进行模型训练。

## 核心流程

1. 数据探查与质量评估：`analyze_data_quality.py`
2. DUA 到 Alpaca 风格格式转换：`convert_dua_to_alpaca.py`
3. 自动化清洗、去重、去噪与隐私脱敏：`clean_alpaca_data.py`
4. 严格 instruction/input/output 格式对齐：`build_instruction_data.py`
5. LaTeX 项目报告生成：`generate_latex_report.py`

## 最终数据

最终 SFT 数据位于 `final_instruction_data/`：

- `ecommerce_train_instruction.json` / `.jsonl`
- `ecommerce_dev_instruction.json` / `.jsonl`
- `ecommerce_test_instruction.json` / `.jsonl`

最终规模：

- train: 376,265
- dev: 4,724
- test: 962

复检结果：

- schema invalid = 0
- empty input = 0
- empty output = 0
- exact duplicate = 0
- input-output duplicate = 0
- train/dev/test input-output overlap = 0

## 报告

LaTeX 报告位于 `report/`：

- `ecommerce_data_pipeline_report.tex`
- `ecommerce_data_pipeline_report.pdf`

报告展示数据流转、清洗规则、清洗前后质量对比和样例。
