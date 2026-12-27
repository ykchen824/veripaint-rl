# VeriPaint-RL: Learning to Paint via Verifiable Rewards

这个仓库做的是让语言模型学会画水彩。模型输出一段 `p5.brush` JavaScript，无头浏览器把它渲染成 512px 的图，一个视觉语言模型比较同组画作并打分，策略按分数做 RL 更新。全程没有成对标注图片，没有可微渲染器，也没有人工评分。我们把它跑在 Fireworks AI 免费 Serverless 训练上，下面记录一次本地 Verifier 主实验的结果。

<img src="docs/figures/hero_gallery.png" width="560" alt="训练过程中表现最好的水彩画作">

*Figure 1.* 训练中拿到高分的画作，对应的 `p5.brush` 代码在 [`docs/figures/best_paintings/`](docs/figures/best_paintings/)。

## 背景：开放式任务没有标准答案

“画一串湿润画法下的深红葡萄”这类任务没有唯一正确答案，也就没有可以逐像素比对的 ground truth。最简单的办法是让一个大模型当裁判，给每张画打 A–J 的分。问题是离散字母很快会挤在一起：三张明显不同的画可能拿到同一个 5 分，组内优势归零，策略学不到东西。

Paint-RL 换了个思路：不看裁判最后说出的字母，而是看它打分那一刻的概率分布；不让一张画单独被审判，而是让同组画作两两比较；不用一个笼统的“画得好不好”，而是拆成主题忠实度、水彩技法、构图与美感三个独立准则。我们把这套做法搬到了 Fireworks AI 免费 Serverless 训练上，策略和验证器共用 GLM-5.3-Flash 这个基座。

有一点容易混淆：验证器虽然和策略同基座，但参数冻结，不会跟着 LoRA 更新。准确地说它是 *same-base-model LLM-as-a-Verifier*，不是“当前策略给自己打分”的 self-verification。后面如果有人要引用“自我验证”这个词，需要留意这个区别。

## 方法：一次训练迭代

```mermaid
flowchart LR
    P["Prompt<br/>256 训练 / 50 留出"] --> S["策略：GLM-5.3-Flash + LoRA r=32<br/>从当前 Checkpoint 采样 p5.brush JS"]
    S --> R["本地 HTTP + 无头 Chromium<br/>渲染 512px 水彩画"]
    R --> V["验证器：冻结基座 GLM-5.3-Flash<br/>循环赛 × 3 准则 × A–T 概率期望"]
    V --> A["解耦 Advantage<br/>编译/长度门控 ⊕ 画质"]
    A --> U["PPO 裁剪 GRPO 更新<br/>Cosine LR + RFT 预热"]
    U --> S
    R --> E["独立评测：DeepSeek-V4.1-Flash<br/>A–J 10 级，不参与训练"]
```

策略模型（LoRA rank 32，temperature 1.0，top-p 0.95，top-k 50，max_tokens 8192）为每个 Prompt 采样 5 段 `p5.brush` 代码，无头 Chromium 把每段代码渲染成 512px 的水彩画。渲染失败、画布空白、或者凑不齐 3 种不同 `brush.*` 调用的，都算没画出来。

然后冻结基座的验证器把同组 5 张画两两配对，每对按 3 个准则各评 2 次，其中一次交换 A/B 顺序。

*Table 1.* 单个 Prompt 在一个训练步里的验证开销。

| 环节 | 计算 | 开销 |
| --- | --- | --- |
| 策略采样 | 1 个 Prompt × 5 个 Rollout | 5 张 512px 水彩画 |
| 成对比较 | 5 张画两两配对 | 10 对 |
| 验证调用 | 10 对 × 3 准则 × 2 次 | 60 次 |

拿到画质分后，我们没有把混合奖励直接拿去做组内归一化，而是把“能不能画出来”和“画得好不好”拆开算优势（见下文），再用 PPO 裁剪（0.8–1.2）更新策略。每 10 步存一次 Checkpoint，留出集交给另一个独立模型 `deepseek-v4p1-flash` 按 A–J 10 级量表评测，它不参与训练奖励。

### 把字母分数转成概率期望

只读模型最终生成的那个字母，20 级量表也只是一道 20 选 1 的选择题。我们的做法是让验证器以 `<score_A>LETTER</score_A>` 收尾，在字母 token 的位置请求 `logprobs=True`，取 `top_logprobs`（≤5）里的合法单字母候选，归一化后算期望分：

$$s = \sum_{l \in \mathcal{L}_{\text{top}}} \tilde{p}(l)\,\phi(l), \quad \phi(l) = 1 - \frac{\text{ord}(l)-\text{ord}(A)}{19}$$

实现上有几个琐碎的坑。GLM 的分词器会把 `>` 或 `**` 和字母合并成一个 token（如 `>B`、` >A`、`**B`），得先剥掉前缀再识别；概率路径不可用时要退回文本字母分数，同时把命中率记到 `env/all/scorer/logprob_frac`。已发布的 run 里这个指标全程是 1.0。

v1 的教训是 `top_logprobs=20`。Fireworks 推理接口的 `--max-logprobs` 上限是 5，超限请求会被静默降级，结果 30 步训练里 logprob 命中率一直是 0，验证器实际上退化成了纯文本采样。v2 改成显式的 5 → 2 → None 阶梯回退：接口拒绝 20 就退到 2，再拒绝就关掉 logprobs 并告警，避免在无概率的情况下继续跑。

### 成对比较与换位重复

- 3 个独立准则：主题与提示词忠实度、水彩技法、构图与美感，各自打分后取均值，避免一个笼统的分数互相干扰；
- 循环赛：5 张画生成 10 对两两比较，对序随机打乱；
- 换位重复 K=2：每对每准则调用 2 次，奇数次交换 A/B 图像顺序以抵消位置偏差；
- 每张画与其余 4 张各比较 3 准则 × 2 次，最多由 24 个评分覆盖后取均值；验证调用使用 temperature 0.2、reasoning_effort low、图像缩放到 448px、并发上限 24。

### 解耦优势：编译与画质分开计算

如果直接对混合奖励做组内归一化，会出现一种尴尬：某张画勉强编译通过但画得很差，而它的同伴全都截断或渲染失败，它反而因为“矮子里拔将军”拿到正优势。为此我们把优势拆成两项（`veripaint_rl/verifier.py:101-151`）：

$$A_i = \text{clip}\Big(\underbrace{0.25\big[(c_i-\bar c) + 0.30(l_i-\bar l)\big]}_{\text{编译/长度门控优势}} + \underbrace{0.75\,(q_i-\bar q_{\text{valid}})}_{\text{画质优势}} - \text{penalty}_i,\; -1.5,\; 1.5\Big)$$

- `c_i` 表示是否编译成功，`l_i` 表示编译成功且代码长度在 300–8000 字符之间，`q_i` 是验证器画质分（未编译为 0）；
- 质量优势只在编译成功的子集内中心化；如果只有 1 张编译成功，就用 `0.75 × 0.5 × (q − 0.5)`，避免单样本组没有梯度；
- 低质门控：编译成功但 `q < 0.35` 时把编译优势截断为 ≤0，防止退化画作靠同组失败样本白拿奖励；
- 超长惩罚：代码超过 8000 字符时按超出比例惩罚，最多 −0.25；
- 全组优势都接近 0 的常量组直接丢弃。

日志里我们仍然记录标量奖励 `r = 0.05·compiled + 0.05·length_ok + 0.90·score`，但真正进入 PPO 更新的是上面这份解耦优势。

### 本地渲染器

渲染是整个循环里最容易被低估的一环。v1 在 Colab 里把 1.1MB 的页面直接塞进 `set_content()`，再配 60 秒超时，结果大页面加载慢，模型逐渐学会写越来越短的代码来“保证编译”，编译率上去了，条件画质却掉了。

本地版换了做法：

- 起一个 `127.0.0.1` 的本地 HTTP 服务，把 `p5.min.js` 与 `p5.brush.js` 作为静态资源托管，临时页面按 token 注册、用完即注销；
- 优先用 D3D11/ANGLE 硬件加速，启动失败自动回退 SwiftShader 软件 WebGL；
- 浏览器池 + 信号量支持 8 路并发渲染，浏览器断连会自动重连；
- 判定链是：JS 语法预检 → `brush.*` 调用计数（至少 3 种不同调用）→ 渲染出 PNG → 空白画布检测，任一环失败都算 `ok=False`。

### 训练稳定性机制

- RFT 冷启动预热：正式 RL 前先从 `step-0000` 采样 16 个 Prompt × 4 个 Rollout，用验证器筛出 `score ≥ 0.55` 的样本（每个 Prompt 最多 2 条），以 cross-entropy 微调 2 个 epoch（lr 5e-5），给策略一个不至于满盘皆输的起点（`--no-rft` 可关）；
- PPO 裁剪 GRPO：loss 为 `ppo`，裁剪区间 0.8–1.2；接口不支持时自动回退 `importance_sampling`；
- Cosine 学习率：2.5e-5 → 1e-5，warmup 3 步；
- 自适应 Prompt 采样：按历史平均奖励给训练 Prompt 加权，低分 Prompt 权重最高 2×，高分最低 1×；
- Collapse Guard：截断率 ≥0.45 或编译率 ≤0.15 连续 3 步就提前终止；
- Serverless Checkpoint Sampling：每 10 步保存 sampler checkpoint 与 trainer state，支持断点续训，`Ctrl+C` 会自动保存 `interrupted` 应急 Checkpoint，并清理残留的免费训练会话。

### Held-out 评测

训练之外，我们留了 25 个从未参与训练的 Prompt，每个采样 3 张画，交给 `deepseek-v4p1-flash` 按 A–J 10 级量表、同样 3 个准则打分，同时记录整体分 `score` 与条件画质 `score_if_compiled`。`eval_checkpoints.py --follow` 可以边训边评并断点续评；`visualize.py` 负责把结果画成训练曲线、Before/After 对比、Progression 联系表和 HTML 画廊。

## 结果：一次实验及其暴露的问题

2026-12-26 的一次本地 Verifier 主实验跑到 step 65，Checkpoint 保存到 step-0060。那次 run 的配置里 `length_adv_coef=0.15`（默认 0.30，上面的公式按默认值写）。Held-out 用 25 个没参与训练的 Prompt，每个采 3 张画，由 `deepseek-v4p1-flash` 按 A–J 10 级量表和同样 3 个准则打分。

*Table 2.* Held-out 评测结果。

| Step | Checkpoint | Overall Score | Score (Compiled) | Compile Pass Rate |
| ---: | --- | ---: | ---: | ---: |
| 0 | `rft-warmup` | 0.4365 | 0.6821 | 64.0% |
| 0 | `step-0000` | 0.4516 | 0.7056 | 64.0% |
| 10 | `step-0010` | 0.5057 | 0.6772 | 74.7% |
| 20 | `step-0020` | **0.6020** | 0.6946 | 86.7% |
| 30 | `step-0030` | 0.5370 | 0.6944 | 77.3% |

前半段是顺利的。整体分从 0.4516 走到 step-0020 的 0.6020，涨了 33%；编译通过率从 64.0% 升到 86.7%；验证器概率打分命中率全程 1.0。

问题出在 step 40 之后。Rollout 截断率（触及 `max_tokens` 被截断的比例）从 0 一路涨到 step 65 的 77%，同期编译通过率从约 0.60 掉到 0.03，整体分回落。大量截断样本里提不出代码，平均代码长度也跟着下降。Collapse Guard 的阈值从 step 47 起反复被触发，step 53–65 甚至连续满足，但那次 run 没有提前停，推测和它经历过多次断点续训、连续计数被重置有关。

<img src="docs/figures/heldout_score.png" width="720" alt="Held-out 分数随训练步数变化">

*Figure 2.* Held-out 分数随训练步数的变化。

<img src="docs/figures/curves.png" width="720" alt="训练曲线：Held-out 分数、条件画质、编译通过率、Verifier 分数、logprob 命中率、代码长度">

*Figure 3.* 训练曲线：Held-out 分数、条件画质、编译通过率、Verifier 分数、logprob 命中率、代码长度。

<img src="docs/figures/before_after.png" width="420" alt="训练前后画作对比">

*Figure 4.* 训练前后画作对比。

## 与 Paint-RL 的差异

*Table 3.* 与 Paint-RL 的差异。

| 维度 | Paint-RL | VeriPaint-RL |
| --- | --- | --- |
| 训练后端 | Tinker（LoRA r=32，800 步） | Fireworks Free Serverless Training（LoRA r=32，默认 80 步） |
| 策略与验证器 | 同一策略模型同时生成与验证 | 策略 = GLM-5.3-Flash + 更新中的 LoRA；验证器 = 冻结基座 GLM-5.3-Flash |
| 验证器打分 | 20 级 A–T，K=4 换位重复，3 准则 | 20 级 A–T，K=2 换位重复，3 准则；top_logprobs 5→2→None 阶梯 + 文本回退 |
| 优势估计 | 组内归一化标量奖励 | 解耦优势（编译/质量分离 + 低质门控 + 超长惩罚 + 裁剪） |
| 冷启动 | 无 | RFT 拒绝采样 SFT 预热 |
| 稳定性机制 | — | PPO→IS 自动回退、自适应 Prompt 采样、Collapse Guard、断点续训 |
| 渲染 | 无头 Chromium 内联页面 | 本地 HTTP 服务 + 浏览器池 + GPU/SwiftShader 回退 + 语法/brush/空白三重判定 |
| Held-out 评测 | DeepSeek-V4.1-Flash / Kimi-K2.6，50 Prompt × 5 | DeepSeek-V4.1-Flash（本地包可用 `--evaluator-model` 切换），25 Prompt × 3 |

## 本地运行

本地运行需要 Python 3.12+、Playwright Chromium 和一个 Fireworks AI API Key。

```bash
# 1. 获取本仓库后，把 Paint-RL 克隆到 third_party/upstream
#    （仓库地址与克隆命令见文末「致谢与引用」）

# 2. 创建虚拟环境并安装依赖
python -m venv .venv
# Windows
.\.venv\Scripts\pip.exe install -r requirements-local.txt
.\.venv\Scripts\python.exe -m playwright install chromium
# Linux / macOS
# .venv/bin/pip install -r requirements-local.txt && .venv/bin/python -m playwright install chromium

# 3. 配置密钥
cp .env.example .env   # 填入 FIREWORKS_API_KEY、HF_TOKEN

# 4. 启动前自检（本地渲染耗时、Tokenizer、logprobs 命中率、评估器可用性）
.\.venv\Scripts\python.exe -m veripaint_rl.smoke_test

# 5. 开始训练（Verifier 主实验）
.\.venv\Scripts\python.exe -m veripaint_rl.train \
    --reward-mode verifier --max-steps 80 --groups-per-batch 6 --group-size 5 --save-every 10

# 6. 另开终端，边训边评
.\.venv\Scripts\python.exe -m veripaint_rl.eval_checkpoints \
    --run-dir runs\<run目录名> --follow --n-eval-prompts 25 --eval-group-size 3

# 7. 可视化（训练曲线、Before/After、画廊）
.\.venv\Scripts\python.exe -m veripaint_rl.visualize --run-dir runs\<run目录名>

# 8. 自定义 Prompt 试画
.\.venv\Scripts\python.exe -m veripaint_rl.playground \
    --run-dir runs\<run目录名> --prompt "Paint a crimson bunch of grapes in wet-on-wet watercolor wash." --num-samples 4
```

训练产物保存在 `runs\<run目录>\`：`curves.png`、`before_after.png`、`paintings\gallery_train.html`、`heldout_eval\paintings\gallery_test.html`。

## 配置速查

*Table 4.* 默认训练配置。

| 设置 | 取值 |
| --- | --- |
| 策略模型 | `accounts/fireworks/models/glm-5p3-flash`，LoRA rank 32，temperature 1.0，top-p 0.95，top-k 50，max_tokens 8192 |
| 训练服务 | Fireworks Free Serverless Training（`training_tier=free`） |
| 优化 | PPO 裁剪 0.8–1.2（失败回退 importance_sampling），Cosine LR 2.5e-5 → 1e-5，warmup 3 步，RFT 预热默认开启 |
| Batch | 每步 6 个 Prompt × 5 个 Rollout，自适应 Prompt 加权采样 |
| 验证器 | 冻结基座 GLM-5.3-Flash，20 级 A–T，3 准则，换位重复 2 次，top_logprobs≤5，temperature 0.2 |
| 解耦 Advantage | 编译 0.25 / 质量 0.75，长度项 0.30，裁剪 ±1.5，低质门控 0.35 |
| 评测 | 25 个 Held-out Prompt × 3 个样本，`deepseek-v4p1-flash`，A–J 10 级 |

## 仓库结构

```text
.
├── veripaint_rl/                   # 本地训练 / 评测 / 可视化 Python 包
│   ├── config.py                   # RunConfig、.env 加载、依赖路径解析
│   ├── fw_sdk.py                   # Fireworks Training SDK 兼容层（tokenizer、RL datum、采样、checkpoint）
│   ├── renderer.py                 # 本地 HTTP 服务 + 无头 Chromium 的 p5.brush 渲染器
│   ├── verifier.py                 # 成对 Verifier、绝对打分器、解耦 Advantage
│   ├── train.py                    # 训练主循环（RFT 预热 + PPO + Cosine LR + Collapse Guard）
│   ├── eval_checkpoints.py         # Held-out 评测（断点续评、--follow 边训边评）
│   ├── visualize.py                # 训练曲线、Before/After、Progression 联系表、HTML 画廊
│   ├── playground.py               # 自定义 Prompt 试画
│   └── smoke_test.py               # 启动前自检
├── docs/figures/                   # README 中使用的实验结果图与精选画作
│   └── best_paintings/             # 精选画作 PNG 与对应 p5.brush 代码
├── third_party/upstream/           # Paint-RL 代码（需自行克隆，不随仓库分发）
├── requirements-local.txt
├── .env.example
└── .gitignore
```

## 致谢与引用

- [OpenVerify-AI/Paint-RL](https://github.com/OpenVerify-AI/Paint-RL)
- [Scaling Self-Verification and RL for Open-Ended Tasks](https://open-verify.com/open-ended-rl)
- [LLM-as-a-Verifier: A General-Purpose Verification Framework](https://arxiv.org/abs/2607.05391)
