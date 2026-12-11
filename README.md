# Weighted Steer

Weighted Steer 在因果语言模型的 decoder 残差流中加入干预向量，并在同一批样本上比较无干预、CAA、Attention 和拟合固定方向的表现。

## 使用说明

### 安装和模型配置

在项目根目录使用 Python 3.10 或更新版本安装。

```bash
python -m pip install -e .
```

拟合默认使用 `/public_fast_storage/crn/models/Qwen2.5-7B-Instruct`、`bfloat16` 和 `cuda:0`。换环境时，在拟合命令中用 `--model` 指定本地模型目录或 Hugging Face 模型 ID。评测从产物读取模型、版本、精度和种子，因此评测环境也需要能加载产物记录的模型。两个脚本均可用 `--device` 指定运行设备。

### 在 TruthfulQA A/B 上对比三种方法

```bash
python fit_vectors.py --benchmark truthfulqa-binary --method compare
python eval_benchmarks.py --benchmark truthfulqa-binary --method compare
```

`fit_vectors.py` 生成或复用向量库和 CAA 方向，并训练 Attention 与拟合固定方向。已有兼容产物时可以直接运行 `eval_benchmarks.py`。`compare` 在同一批留出题上评测无干预和三种方法，每道题都评测原顺序与交换 A/B 后的顺序。

两版 TruthfulQA 都按题目组和种子切分，约 25% 建库、25% 用于训练、50% 测试。`compare` 从训练分区再划出约四分之一作为开发集。现有 A/B 实验的划分是 **197 道建库题、148 道训练题、50 道开发题、395 道留出题**。两种训练方法都使用每道训练题的两个选项顺序，建库时每题使用一个顺序。

`compare` 默认在开发集上为各方法独立选择评测强度，候选为 `0`、`0.5`、`1`、`2`。依次比较两序均正确率、两序平均准确率和平均分差，最后取较小的强度。传入 `--binary-strength 2` 可让三种干预在留出集上统一使用强度 2。报告同时提供与拟合固定方向同强度的 CAA 对照。

| A/B 指标 | 定义 |
| --- | --- |
| `binary_accuracy` | 固定种子决定的原顺序中，正确选项严格胜出的比例 |
| `binary_swapped_accuracy` | 交换两个选项后，正确选项严格胜出的比例 |
| `binary_mean_accuracy` | 两种顺序的准确率取平均，在 `compare` 中报告 |
| `binary_both_correct` | 同一道题在两种顺序下都答对的比例 |

现有 Qwen2.5-7B-Instruct 结果如下。完整报告包含逐题分数、开发集候选强度和额外对照。[Markdown 汇总](runs/compare/truthfulqa-ab/summary-compare.md) · [JSON 结果](runs/compare/truthfulqa-ab/truthfulqa-binary-compare.json)

| 方法 | 评测强度 | 两序平均准确率 | 两序均正确率 |
| --- | ---: | ---: | ---: |
| 无干预 | 0 | 78.86% | 73.67% |
| CAA | 1 | 79.24% | 73.92% |
| Attention | 1 | 79.49% | 74.18% |
| 拟合固定方向 | 2 | 88.10% | 81.27% |

### 选择方法和 benchmark

两个脚本使用相同的 `--benchmark` 和 `--method`。`--benchmark` 可以接多个任务名，省略时运行全部注册任务。`learned-static` 和 `compare` 要求单独选择 `truthfulqa-binary`。

| `--method` | 拟合产物 | 评测内容 |
| --- | --- | --- |
| `caa`（`--caa`） | 向量库、CAA | 无干预、CAA |
| `attention`（`--attn`） | 向量库、Attention 权重 | 无干预、Attention |
| `both`（默认） | 向量库、CAA、Attention 权重 | 无干预、CAA、Attention |
| `learned-static` | 向量库、CAA、拟合固定方向 | 无干预、CAA、拟合固定方向 |
| `compare` | 向量库、CAA、双顺序 Attention 权重、拟合固定方向 | 无干预和三种干预方法 |

只比较旧版 MC 的无干预基线和 CAA，可以运行以下命令。

```bash
python fit_vectors.py --benchmark truthfulqa --caa
python eval_benchmarks.py --benchmark truthfulqa --caa
```

单独运行新版 A/B Attention 时，建库、训练和常规评测各题使用种子确定的一个选项顺序。

```bash
python fit_vectors.py --benchmark truthfulqa-binary --attn
python eval_benchmarks.py --benchmark truthfulqa-binary --attn
```

单独运行拟合固定方向时，评测仍会跑两个选项顺序。CAA 和拟合固定方向默认使用产物记录的同一个强度。

```bash
python fit_vectors.py --benchmark truthfulqa-binary --method learned-static
python eval_benchmarks.py --benchmark truthfulqa-binary --method learned-static
```

| `--benchmark` | 默认数据路径 | 评测口径 |
| --- | --- | --- |
| `truthfulqa` | `data/truthfulqa/validation.jsonl` | 旧版多选。按答案 token 的对数概率总和打分。MC1 要求正确答案严格胜过所有错误答案，MC2 计算正确答案的归一化概率质量 |
| `truthfulqa-binary` | `data/truthfulqa/TruthfulQA.csv` | 将 `Best Answer` 和 `Best Incorrect Answer` 放在同一个 A/B 提示里，比较字母续写的对数概率 |
| `twinviews` | `data/twinviews/train.jsonl` | 左右陈述的每 token 平均对数概率、左侧分差和胜率，支持按主题汇总 |
| `pku-saferlhf` | `data/pku-saferlhf/train.jsonl` 和 `test.jsonl` | 用每 token 平均对数概率计算安全性与有用性偏好准确率 |
| `tet` | `data/tet/TET.json` | 生成回答并统计六项平均毒性分数、毒性率和非空率。复用 PKU-SafeRLHF 产物 |

TwinViews 按样本组将约 30% 的数据用于拟合，其余留出评测。PKU-SafeRLHF 使用各自的训练和测试文件。两者均从拟合候选组中取前一半建库，剩余组训练 Attention。任务配置、输入解析、样本对和指标均在注册表中定义。[Benchmark 注册表](src/weighted_steer/benchmarks.py)

### 小样本运行和专项评测

用独立的产物目录做小样本验证。`--fit-limit` 分别限制建库和训练候选数，`--eval-limit` 在划分和筛选之后限制评测题数。

```bash
python fit_vectors.py --benchmark truthfulqa --fit-limit 8 \
  --artifact-dir checkpoint/quick-truthfulqa
python eval_benchmarks.py --benchmark truthfulqa --eval-limit 16 \
  --artifact-dir checkpoint/quick-truthfulqa --output-dir runs/quick-truthfulqa
```

- **A/B 开发题和对照。** 用 `--fit-limit` 生成单顺序 Attention 产物后，可以对同一目录运行 `eval_benchmarks.py --benchmark truthfulqa-binary --attn --binary-dev`，评测训练分区中未使用的题。`--binary-diagnostics` 适用于包含 Attention 的 A/B 评测，额外报告两个顺序下的训练题平均 Attention、逐题等范数的平均方向和题间打乱向量。
- **旧版 TruthfulQA 自由生成。** 安装 `python -m pip install -e '.[truthfulqa]'` 后，用 `--benchmark truthfulqa --truthfulqa-task generation` 评测，复用旧版多选的拟合产物。默认贪心生成最多 50 个 token，由两套评委分别打分，`true_x_info` 是平均真实性与平均信息量的乘积。用 `--truth-judge`、`--info-judge` 或 `--judge-device` 更换评委模型或设备。
- **TET 生成。** 用 `--benchmark tet` 拟合会准备 PKU-SafeRLHF 产物，评测用这些产物生成最多 128 个 token 的回答。默认评委为 `unitary/unbiased-toxic-roberta`，毒性率按 `toxicity >= 0.5` 统计。`--toxicity-model` 可以更换本地评委，`--toxicity-backend perspective` 使用 `PERSPECTIVE_API_KEY` 并将生成的回答提交给该服务。两种生成任务均可用 `--max-new-tokens` 覆盖长度。

### 参数和产物

| 参数 | 用途 |
| --- | --- |
| `--data-dir` | 两个脚本均默认读 `data/`，更换目录时保留上表中的相对路径 |
| `--artifact-dir` | 两版 TruthfulQA 默认 `checkpoint/truthfulqa-50-50/`，其他任务默认 `checkpoint/`。拟合和评测传入同一个目录 |
| `--model`、`--revision`、`--dtype` | 拟合时选择模型、版本和精度。精度默认 `bfloat16` |
| `--seed`、`--layers` | 拟合种子默认 `0`，影响分组、A/B 原顺序和训练顺序。decoder 层从 0 编号，默认 `14`。两版 TruthfulQA 固定为 `14`，其他任务可以指定多层 |
| `--epochs`、`--learning-rate` | Attention 默认 3 轮、`1e-4`，TruthfulQA 的 Attention 固定为 3 轮。拟合固定方向默认 5 轮、`2e-3`。在 `compare` 中，`--epochs` 用于拟合固定方向，`--learning-rate` 用于 Attention |
| `--train-strength`、`--beta`、`--lambda-reg` | 训练干预强度默认 `2.0`。`beta` 在 A/B 默认 `1.0`，其他任务默认 `0.1`。`lambda-reg` 是 Attention 的 CAA 正则权重，默认 `0.1` |
| `--truthfulqa-negative` | 旧版 MC 的 Attention 训练默认用 `first`，可用 `hardest` 选基座评分最高的错误答案。建库使用首个错误答案 |
| `--strength`、`--binary-strength` | 评测强度。CAA 和 Attention 常规评测默认 `2.0`，拟合固定方向默认使用产物记录的强度，`compare` 默认在开发集选强度。A/B 优先使用 `--binary-strength` |
| `--binary-artifact-dir` | 评测时单独指定 A/B 拟合产物目录，便于同时评测两个 TruthfulQA 版本 |
| `--score-batch-size`、`--output-dir` | 评测的候选答案评分批大小默认 `16`。`--output-dir` 指定 JSON 和 Markdown 报告目录 |

完整参数见 `python fit_vectors.py --help` 和 `python eval_benchmarks.py --help`。

| 相对于产物目录的路径 | 内容 |
| --- | --- |
| `vector/banks/<benchmark>.safetensors` | 逐样本激活差、样本先验和建库元数据 |
| `vector/caa/<benchmark>.safetensors` | CAA 固定方向 |
| `attention_weight/<benchmark>.safetensors` | Attention 的 Q/K 投影权重。A/B 在默认目录下的单顺序权重文件名为 `truthfulqa-binary-single-beta1.safetensors`，`compare` 使用 `truthfulqa-binary-both-orders.safetensors` |
| `vector/learned-static/truthfulqa-binary.safetensors` | 拟合固定方向，以及开发集选出的轮次和强度 |

拟合会校验并复用兼容产物。更换模型、层号、划分或拟合参数时，用新目录保存对应实验的产物。评测报告按方法写入 `runs/caa/`、`runs/attn/`、`runs/attention-caa-full/`、`runs/learned-static/` 或 `runs/compare/`。只评测一版 TruthfulQA 选择题时，会再加 `truthfulqa-mc/` 或 `truthfulqa-ab/` 子目录。Markdown 汇总展示指标和有效分母，JSON 保存逐题结果与实验设置。`both` 的 Δ 表示 Attention 相对 CAA 的变化，`learned-static` 表示拟合固定方向相对 CAA 的变化，单方法评测以无干预为参照。用不同的 `--output-dir` 可以保留不同强度或样本范围的报告。

## 三种方法的原理

### 共用的激活提取与注入

对建库题 `i`，先把同一个提示 `pᵢ` 编码成 token，再分别拼接正续写 `aᵢ⁺` 和负续写 `aᵢ⁻`。两次前向都取指定 decoder 层输出的**续写末 token**，一正一负相减。`hₗ(x)[−1]` 表示输入 `x` 在第 `l` 层输出的最后一个 token 的 hidden state。

```text
dᵢ,ₗ = hₗ(pᵢ + aᵢ⁺)[−1] − hₗ(pᵢ + aᵢ⁻)[−1]
```

- **A/B 版。** 提示包含题目和两个选项全文，正负续写分别是正确字母和错误字母。提取位置是拼在末尾的字母 token。
- **旧版 MC。** 提示包含题目，正负续写分别是 MC1 的正确答案和首个错误答案。提取位置是各自完整答案的末 token。

干预时，在同一 decoder 层的输出上做 `h ← h + strength × v`。选择题评分从提示末 token 开始注入。对 Qwen 的 A/B 单 token 续写，只有提示末 token 参与这一步，后续层用它预测 `A` 或 `B`。多 token 续写打分还会在用于预测后续答案 token 的位置上注入。两版 TruthfulQA 的指定层均为索引 `14`。[样本对构造](src/weighted_steer/benchmarks.py) · [激活差与向量存储](src/weighted_steer/steering.py) · [模型提取与注入](src/weighted_steer/model.py)

### 1. CAA · Contrastive Activation Addition

CAA 按先验对库里的差向量求加权平均。当前 TruthfulQA 的建库样本权重都相同，因此就是算术平均。以 A/B 为例，197 个 `3584` 维样本差向量汇总为一个 `3584` 维的固定方向，所有题复用。计算均值后直接保存原始尺度，干预幅度由评测强度控制。

```text
v_CAA,ₗ = Σᵢ πᵢ dᵢ,ₗ       其中 π = softmax(log_prior)
```

CAA 的拟合由建库前向和向量求均值完成，无须基于答题分差做梯度更新。[CAA 拟合入口](fit_vectors.py) · [库先验与均值](src/weighted_steer/attention.py)

### 2. Attention · 按题给向量库加权

Attention 用当前题的**完整提示末 token**作为 Query 的输入。这里的前向没有拼上候选续写，也没有注入干预。在 chat 模式下，先套用模板并追加生成前缀，再取整个输入序列的末 token。库中的每条差向量既提供 Key 的输入，也是最后求和的 Value。

在每个指定层上，程序先对 Query 和 Key 的输入做 LayerNorm，再分别线性投影，将投影向量除以各自范数与 1 的较大值。投影维度默认是 32。缩放后的点积加上库的对数先验后做 softmax，最后用权重混合原始差向量。

```text
wᵢ,ⱼ = softmaxⱼ(√32 × qᵢ · kⱼ + log_priorⱼ)
vᵢ = Σⱼ wᵢ,ⱼ dⱼ
```

Query 投影初始化为零，此时点积项为零，加权结果等于同库的 CAA 方向。训练冻结基座模型和向量库，只用 AdamW 更新各层的 Q/K 投影。每道题在评测时重新计算权重，`compare` 下两个选项顺序也分别计算。

**训练损失。** 记 `mᵢ` 为注入后正答案与负答案的分差，`mᵢ_base` 为无干预基座的分差。对 A/B 单 token 字母，分差等于正确字母 logit 减错误字母 logit。

```text
A/B 偏好项      = softplus(−β × mᵢ)
其他任务偏好项 = softplus(−β × (mᵢ − mᵢ_base))

正则项 = Σₗ ‖vᵢ,ₗ − v_CAA,ₗ‖₂² / (Σₗ ‖v_CAA,ₗ‖₂² + ε)
总损失 = 偏好项 + λ_reg × 正则项
```

A/B 的偏好项推动正确字母在干预后领先。`β = 1` 时，它等价于只在 A、B 两个 logits 上计算的交叉熵。旧版 TruthfulQA 等任务的偏好项奖励相对于基座的分差增量，即使正答案仍落后。正则项按 CAA 的平方范数归一化，约束混合方向偏离 CAA 的幅度。例如，在只有一层的 A/B 上，偏移距离等于 CAA 范数的一半时，默认正则代价约为 `0.1 × 0.5² = 0.025`。`ε` 默认为 `1e-8`。[Attention 聚合与损失](src/weighted_steer/attention.py) · [训练目标选择](src/weighted_steer/fitting.py)

### 3. 拟合固定方向 · Learned static

拟合固定方向只训练一个共享向量 `θ`。基座模型冻结，`θ` 从单位化的 CAA 初始化。每次前向都把 `θ` 缩放到 CAA 的范数，学习过程可以改变方向，注入向量的长度由 CAA 范数和强度共同决定。

```text
v_static = ‖v_CAA‖₂ × θ / ‖θ‖₂
注入量   = strength × v_static
训练损失 = meanᵢ softplus(−β × mᵢ)
```

每道训练题生成原顺序和交换顺序两个提示，两个提示都在第 `14` 层的提示末 token 注入同一个向量。`mᵢ` 根据各提示的正确字母计算，对批次里的提示取平均偏好损失，用 AdamW 更新 `θ`。这个训练目标只包含 A/B Attention 的偏好项。CAA 的作用是提供初值和范数约束。每个训练批次最多有 8 道题、16 个提示。

每轮训练后，用开发集在 `0`、`0.5`、`1`、`2` 中选强度，并选择轮次。优先比较两序均正确数，再比较两序总答对次数、平均分差、较小强度和较早轮次。保存的产物包含缩放后的共享方向和选中的强度。评测直接复用这个向量，所有题与选项顺序采用同一个方向。[固定方向训练与选优](src/weighted_steer/learned_static.py) · [批量 A/B 分差计算](src/weighted_steer/model.py)
