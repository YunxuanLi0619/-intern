# 步骤二：自动化清洗、去重、去噪与隐私脱敏报告

## 清洗策略

1. 校验 Alpaca 三字段：`instruction/input/output`。
2. 删除空字段、占位输出和完全重复样本。
3. 使用可审计规则表在本地完成隐私脱敏：手机号、电话、身份证、邮箱、链接、微信/QQ、姓名字段、地址字段、长订单号/商品 ID。
4. 可选启用本地 NER 补充识别。规则先执行，NER 只补充人名和地点实体，不替代结构化隐私规则。
5. 保留客服场景中可能合理的短回复，但统计其数量；如需删除可加 `--drop-short-output`。
6. 保留 test 优先，其次 dev，从 train 中删除与 dev/test 完全相同的 input-output，降低数据泄漏。

## 脱敏规则定义

| rule | method | replacement | description |
| --- | --- | --- | --- |
| id_card | regex | `<身份证号>` | 18 位大陆身份证号，要求左右不能继续连接数字。 |
| phone | regex | `<手机号>` | 大陆手机号，1 开头且第二位为 3-9。 |
| landline | regex | `<电话>` | 固定电话或区号电话。 |
| email | regex | `<邮箱>` | 邮箱地址。 |
| url | regex | `<链接>` | http/https/www 链接。 |
| account | field_regex | `\1：<账号>` | 显式微信、VX、QQ 字段后的账号串。 |
| name_field | field_regex | `\1：<姓名>` | 显式姓名字段，如收件人、联系人、买家姓名等。避免泛化识别人名以降低误杀。 |
| address_field | field_regex | `\1：<地址>` | 显式地址字段后的地址片段，如收货地址、退货地址、商家地址。 |
| address_like | regex | `<地址>` | 明显省市区县 + 路街巷号楼室结构的地址片段。 |
| long_digit_id | regex | `<ID>` | 8 位及以上连续数字，覆盖订单号、商品 ID、物流号等无法稳定区分的编号。 |

## NER 补充识别配置

- enabled: `True`
- backend: `heuristic`
- description: 规则脱敏先执行，NER 只补充识别规则可能漏掉的人名和地点实体。NER 不处理手机号、身份证、订单号等结构化隐私。
- labels: `{"PER": "<姓名>", "PERSON": "<姓名>", "NR": "<姓名>", "LOCATION": "<地址>", "NS": "<地址>", "GPE": "<地址>", "LOC": "<地址>"}`

## 分 split 清洗结果

| split | input rows | output rows before cross split | final rows | exact duplicates removed | IO duplicates removed | short output <=4 | unique inputs | unique outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 500000 | 380370 | 378336 | 117634 | 0 | 123418 | 367561 | 107525 |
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
| ner_heuristic_loc | 621 | 5 | 2 |
| ner_heuristic_per | 9779 | 116 | 17 |
| phone | 21 | 0 | 0 |

## 说明

- 短客服回复如“好的”“嗯嗯”在业务中可能有效，默认不删除，只做统计。
- 长数字串统一脱敏为 `<ID>`，可覆盖订单号、商品 ID、物流号等无法可靠区分的编号。
- 地址和姓名采用保守规则，只处理显式字段或明显地址片段，避免误删普通对话内容。
