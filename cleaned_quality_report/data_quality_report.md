# 电商客服数据探查与质量评估报告

## 1. 任务定位

本项目将 DUA 格式的电商客服多轮对话数据转换为 Alpaca 指令微调格式，主任务是“根据多轮上下文生成下一句客服回复”。因此质量评估重点关注：格式合法性、可训练样本量、上下文长度、回复质量、重复度、噪声与数据泄漏。

## 3. Alpaca 转换结果检查

| split | rows | schema invalid | empty output | unique inputs | unique outputs | input chars | output chars |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| train | 378336 | 0 | 0 | 365750 | 107326 | min=11, mean=78.83, p50=61, p95=186, p99=250, max=531 | min=1, mean=12.28, p50=8, p95=39, p99=67, max=316 |
| dev | 4754 | 0 | 0 | 4654 | 3275 | min=11, mean=81.03, p50=63, p95=195, p99=260, max=466 | min=1, mean=12.03, p50=8, p95=38, p99=66, max=159 |
| test | 970 | 0 | 0 | 953 | 758 | min=11, mean=82.76, p50=64, p95=190, p99=257, max=476 | min=1, mean=12.27, p50=8, p95=39, p99=63, max=114 |

## 4. 主要质量问题

| split | short output <=4 chars | long digit sequence | URL/web ref | merged instruction pattern | exact duplicate extra | pair duplicate extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 122737 | 0 | 0 | 0 | 0 | 0 |
| dev | 1584 | 0 | 0 | 0 | 0 | 0 |
| test | 303 | 0 | 0 | 0 | 0 | 0 |

## 5. 跨数据集泄漏检查

| comparison | exact overlap | input-output overlap | input overlap | output overlap |
| --- | ---: | ---: | ---: | ---: |
| train_vs_dev | 0 | 0 | 190 | 2698 |
| train_vs_test | 0 | 0 | 52 | 634 |
| dev_vs_test | 0 | 0 | 21 | 141 |

## 6. 结论与处理建议

1. 保留 `train/dev/test` 三份划分：train 用于训练，dev 用于调参与选 checkpoint，test 只用于最终评估。
2. 主任务使用 `label=1` 正样本生成 Alpaca SFT 数据；负样本不进入生成式训练，可另存为 judge/质检任务。
3. 对短回复、长数字串、重复样本做标记；是否删除要结合业务目标，客服话术重复本身不一定是错误。
4. 对含长数字串的样本建议做脱敏，例如把订单号、商品 ID 替换成 `<ID>` 或 `<商品ID>`。
5. 对超过上下文窗口的样本保留最后若干轮；当前转换脚本默认保留最后 10 轮，适合模拟真实客服“最近上下文更重要”的场景。
6. 抽样人工复核 50-100 条，重点看 output 是否确实是自然客服回复、是否存在角色错乱和明显错误答案。
