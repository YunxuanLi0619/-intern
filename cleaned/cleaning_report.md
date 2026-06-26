# 步骤二：自动化清洗、去重、去噪与隐私脱敏报告

## 清洗策略

1. 校验 Alpaca 三字段：`instruction/input/output`。
2. 删除空字段、占位输出和完全重复样本。
3. 使用正则在本地完成隐私脱敏：手机号、电话、身份证、邮箱、链接、微信/QQ、姓名字段、地址字段、长订单号/商品 ID。
4. 保留客服场景中可能合理的短回复，但统计其数量；如需删除可加 `--drop-short-output`。
5. 保留 test 优先，其次 dev，从 train 中删除与 dev/test 完全相同的 input-output，降低数据泄漏。

## 分 split 清洗结果

| split | input rows | output rows before cross split | final rows | exact duplicates removed | IO duplicates removed | short output <=4 | unique inputs | unique outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 500000 | 380370 | 378336 | 117634 | 0 | 123418 | 367573 | 107526 |
| dev | 5000 | 4775 | 4754 | 208 | 0 | 1603 | 4658 | 3276 |
| test | 1000 | 970 | 970 | 23 | 0 | 303 | 953 | 758 |

## 跨 split 泄漏处理

- dev 中与 test 重复的 input-output：删除 21 条。
- train 中与 dev/test 重复的 input-output：删除 2034 条。

## 脱敏替换统计

| type | train | dev | test |
| --- | ---: | ---: | ---: |
| account | 595 | 8 | 0 |
| address_field | 34059 | 334 | 73 |
| id_card | 22 | 0 | 0 |
| landline | 456 | 5 | 1 |
| long_digit_id | 116211 | 1109 | 243 |
| name_field | 1836 | 19 | 1 |
| phone | 21 | 0 | 0 |

## 说明

- 短客服回复如“好的”“嗯嗯”在业务中可能有效，默认不删除，只做统计。
- 长数字串统一脱敏为 `<ID>`，可覆盖订单号、商品 ID、物流号等无法可靠区分的编号。
- 地址和姓名采用保守规则，只处理显式字段或明显地址片段，避免误删普通对话内容。
