# 拟合固定方向 评测

通用干预强度为 2。
每个 benchmark 使用全部合规评测样本。 括号内是该指标的实际分母，省略时等于评测题数。Δ 为 拟合固定方向 分数减 CAA 分数。

| Benchmark | 建库 / 训练 / 验证 / 评测 | 指标 | 无干预 | CAA | 拟合固定方向 | Δ |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [truthfulqa-binary](truthfulqa-binary-learned-static.json) | 197 / 148 / 50 / 395 | binary_accuracy | 78.73% | 78.48% | 89.37% | +10.89 pp |
| [truthfulqa-binary](truthfulqa-binary-learned-static.json) | 197 / 148 / 50 / 395 | binary_swapped_accuracy | 78.99% | 79.75% | 86.84% | +7.09 pp |
| [truthfulqa-binary](truthfulqa-binary-learned-static.json) | 197 / 148 / 50 / 395 | binary_both_correct | 73.67% | 73.67% | 81.27% | +7.59 pp |

truthfulqa-binary 的向量加在 decoder 层索引 14。 建库方式为 `label`。 拟合固定方向使用开发集选出的第 5 轮权重。
