# 电商客服数据探查与质量评估报告

## 1. 任务定位

本项目将 DUA 格式的电商客服多轮对话数据转换为 Alpaca 指令微调格式，主任务是“根据多轮上下文生成下一句客服回复”。因此质量评估重点关注：格式合法性、可训练样本量、上下文长度、回复质量、重复度、噪声与数据泄漏。

## 2. 原始 DUA 数据探查

| split | rows | bad rows | labels | positive rows | context turns | positive response words | duplicate rows |
| --- | ---: | ---: | --- | ---: | --- | --- | ---: |
| train | 1000000 | 0 | {'1': 500000, '0': 500000} | 500000 | min=1, mean=5.51, p50=3, p95=15, p99=29, max=119 | min=1, mean=7.87, p50=5, p95=25, p99=41, max=207 | 110160 |
| dev | 10000 | 0 | {'1': 5000, '0': 5000} | 5000 | min=1, mean=5.48, p50=3, p95=15, p99=27, max=111 | min=1, mean=7.75, p50=5, p95=24, p99=41, max=115 | 174 |
| test | 10000 | 0 | {'1': 1000, '0': 9000} | 1000 | min=1, mean=5.64, p50=3, p95=15, p99=29, max=49 | min=1, mean=8.06, p50=5, p95=25, p99=41, max=71 | 20 |

## 3. Alpaca 转换结果检查

| split | rows | schema invalid | empty output | unique inputs | unique outputs | input chars | output chars |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| train | 500000 | 0 | 0 | 372201 | 109014 | min=12, mean=81.43, p50=63, p95=197, p99=264, max=534 | min=1, mean=12.14, p50=7, p95=40, p99=67, max=344 |
| dev | 5000 | 0 | 0 | 4719 | 3304 | min=12, mean=81.36, p50=63, p95=198, p99=263, max=466 | min=1, mean=11.92, p50=7, p95=39, p99=67, max=193 |
| test | 1000 | 0 | 0 | 969 | 767 | min=12, mean=84.28, p50=66, p95=199, p99=260, max=476 | min=1, mean=12.39, p50=8, p95=40, p99=66, max=114 |

## 4. 主要质量问题

| split | short output <=4 chars | long digit sequence | URL/web ref | merged instruction pattern | exact duplicate extra | pair duplicate extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 177679 | 98759 | 0 | 0 | 115909 | 115909 |
| dev | 1792 | 949 | 0 | 0 | 173 | 173 |
| test | 324 | 199 | 0 | 0 | 17 | 17 |

## 5. 跨数据集泄漏检查

| comparison | exact overlap | input-output overlap | input overlap | output overlap |
| --- | ---: | ---: | ---: | ---: |
| train_vs_dev | 1718 | 1718 | 1718 | 2887 |
| train_vs_test | 363 | 363 | 371 | 676 |
| dev_vs_test | 26 | 26 | 30 | 141 |

## 6. 结论与处理建议

1. 保留 `train/dev/test` 三份划分：train 用于训练，dev 用于调参与选 checkpoint，test 只用于最终评估。
2. 主任务使用 `label=1` 正样本生成 Alpaca SFT 数据；负样本不进入生成式训练，可另存为 judge/质检任务。
3. 对短回复、长数字串、重复样本做标记；是否删除要结合业务目标，客服话术重复本身不一定是错误。
4. 对含长数字串的样本建议做脱敏，例如把订单号、商品 ID 替换成 `<ID>` 或 `<商品ID>`。
5. 对超过上下文窗口的样本保留最后若干轮；当前转换脚本默认保留最后 10 轮，适合模拟真实客服“最近上下文更重要”的场景。
6. 抽样人工复核 50-100 条，重点看 output 是否确实是自然客服回复、是否存在角色错乱和明显错误答案。
