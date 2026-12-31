# Token Lab

> 本地 GPU 推理的成本与吞吐实验台：把「一张卡、每小时多少钱」换算成「每百万 token 多少钱」。

[Dashboard](dashboard.html) · [原始结果 JSON](data/a100-qwen3-8b-bf16.json) · [结果 CSV](data/results.csv) · [复现脚本](scripts/run_bench.sh)

在 AutoDL 的 **A100-PCIE-40GB** 上，用 **vLLM 0.36.0** 跑 **Qwen3-8B BF16**，实测 1K/4K 输入、512 输出、不同并发下的吞吐、TTFT、TPOT 和每百万 token 成本。完整可视化在 [`dashboard.html`](dashboard.html)，本文说明实验方法、结果、结论和复现方式。

---

## TL;DR

- **并发是最大的成本杠杆。** 1K 输入下，并发从 1 提到 32，输出吞吐从 **73.13 → 1,377.20 tok/s**（18.8×），每百万输出 token 成本从 **¥12.46 → ¥0.66**（约 18.9×）。
- **c=8 是交互甜点。** 1K c=8：TTFT **67.4 ms**、TPOT **14.45 ms**、输出 **549.54 tok/s**、成本 **¥1.66/百万输出 token**。c=32 更便宜，但 TTFT 697 ms、TPOT 21.86 ms，更适合批处理。
- **4K 上下文有明显代价。** 4K c=8 的输出吞吐比 1K c=8 低约 34%，TTFT 从 67 ms 升到 1,111 ms，成本从 ¥1.66 升到 ¥2.52/百万输出 token。
- **40GB 卡也有 KV cache 边界。** 4K×32 约需 147,456 个 KV token，超过这台 A100 实际可用的 138,752；4K×16 才能放下。24GB 卡会更紧。
- **A100 40GB 的 c=32 成本是 ¥0.66/百万输出 token、¥0.22/百万总 token。** 是否比 API 便宜，取决于 API 的输出 token 报价；见文末盈亏平衡表。

---

## 实验环境

| 项目 | 值 |
|---|---|
| 平台 | AutoDL 按量计费实例 |
| GPU | NVIDIA A100-PCIE-40GB（40GB HBM2e） |
| GPU 租金 | **¥3.28 / 小时** |
| 模型 | Qwen/Qwen3-8B，BF16 |
| 权重 | 16,381,470,720 bytes ≈ **15.26 GiB** |
| 推理框架 | vLLM **0.36.0** |
| PyTorch | 2.14.0+cu130 |
| CUDA / Driver | 13.5 / 620.70.10 |
| 服务参数 | `--max-model-len 8192 --gpu-memory-utilization 0.9` |
| 实际 KV cache | **138,752 tokens** |
| 8,192-token 请求最大并发 | 16.94× |
| 数据日期 | 2026-12-30 |

### 模型与 KV 尺寸

Qwen3-8B 有 36 层、8 个 KV head、head_dim 128。BF16 的 K/V 每 token 占：

```
2 (K,V) × 36 层 × 8 KV heads × 128 head_dim × 2 bytes = 147,456 bytes = 144 KiB
```

1K 输入 + 512 输出、c=32 时需要约 49,152 个 KV token（6.75 GiB）；4K 输入 + 512 输出、c=32 时需要约 147,456 个 KV token（20.25 GiB）。这就是为什么 40GB 卡在 4K×32 上放不下，而 4K×16 可以。

---

## 测试矩阵

benchmark 使用 vLLM 自带的 `vllm bench serve`：

- 数据集：`random`，输入长度固定（`--random-range-ratio 0.0`）
- 输出长度：512，`--ignore-eos`
- 1K 输入：c=1 / 8 / 32
- 4K 输入：c=8 / 16
- 1K c=32 使用 128 个 prompts，其余 32 个
- 每个配置跑一次；`--request-rate inf`，由 `--max-concurrency` 限制并发
- 服务端：`vllm serve /root/autodl-tmp/Qwen3-8B --served-model-name qwen3-8b --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.9 --port 8000`

> `--random-range-ratio` 在 vLLM 0.36.0 里是「变化范围」，不是「固定比例」：`1.0` 会从 0 到 `random_input_len` 之间取长度，导致最小输入为 0 而报错；`0.0` 才固定为 `random_input_len`。

### 成本公式

```
GPU 每百万输出 token 成本 = GPU 每小时价格 / (输出 tok/s × 3600) × 1,000,000
GPU 每百万总 token 成本   = GPU 每小时价格 / (总 tok/s × 3600) × 1,000,000
```

“总 token”包含输入和输出；“输出 token”只算生成部分。输出成本更适合生成型负载，总 token 成本更适合输入占比高的负载。

---

## 全部结果

按 **¥3.28/小时** 折算：

| 上下文 | 并发 | Prompts | 时长 s | 输出 tok/s | 总 tok/s | TTFT 均值 ms | TPOT 均值 ms | ¥/百万输出 | ¥/百万总 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1 | 32 | 224.04 | 73.13 | 219.39 | 96.56 | 13.51 | **12.46** | **4.15** |
| 1K | 8 | 32 | 29.81 | 549.54 | 1,648.61 | 67.40 | 14.45 | **1.66** | **0.55** |
| 1K | 32 | 128 | 47.59 | 1,377.20 | 4,131.59 | 697.11 | 21.86 | **0.66** | **0.22** |
| 4K | 8 | 32 | 45.33 | 361.45 | 3,253.09 | 1,110.79 | 19.95 | **2.52** | **0.28** |
| 4K | 16 | 32 | 26.92 | 608.62 | 5,477.59 | 1,510.20 | 23.28 | **1.50** | **0.17** |

完整 median/P99、ITL 等字段见 [`data/a100-qwen3-8b-bf16.json`](data/a100-qwen3-8b-bf16.json)。

### 并发扩展（1K）

- c=1：73.13 输出 tok/s，TPOT 13.51 ms。单路 8B 只能跑到 A100 的一小部分算力。
- c=8：549.54 输出 tok/s（7.5×），TTFT 反而从 96.56 降到 67.40 ms（批处理/测量波动），TPOT 14.45 ms。
- c=32：1,377.20 输出 tok/s（c=8 的 2.5×），但 TTFT 697.11 ms、TPOT 21.86 ms。吞吐继续增长，延迟代价开始明显。

### 4K 上下文

- 4K c=8：361.45 输出 tok/s，TTFT 1,110.79 ms，TPOT 19.95 ms，¥2.52/百万输出 token。
- 4K c=16：608.62 输出 tok/s，TTFT 1,510.20 ms，TPOT 23.28 ms，¥1.50/百万输出 token。
- 4K×32 需要约 147,456 个 KV token，超过实际 KV cache 138,752；本次没有运行，避免 OOM/排队导致的失真。

---

## 显存账本

权重约 **15.26 GiB**；每 token KV 约 **144 KiB**。下表是「权重 + KV」的理论值，不含激活、CUDA graph 和碎片。40GB 列以服务器实际报告的 **138,752 个 KV token** 为准；24GB 列按 0.9 利用率估算（24 × 0.9 = 21.6 GiB），**不是实测**。

| 场景 | KV tokens | KV GiB | 权重 + KV GiB | 40GB A100 | 24GB 4090（估算） |
|---|---:|---:|---:|---|---|
| 1K + 512, c=8 | 12,288 | 1.69 | 16.95 | 够 | 可 |
| 1K + 512, c=32 | 49,152 | 6.75 | 22.01 | 够 | 很紧 / 可能不够 |
| 4K + 512, c=8 | 36,864 | 5.06 | 20.32 | 够 | 很紧 / 可能不够 |
| 4K + 512, c=16 | 73,728 | 10.13 | 25.38 | 够 | 不够 |
| 4K + 512, c=32 | 147,456 | 20.25 | 35.51 | **不够**（147,456 > 138,752） | 不够 |

结论：24GB 卡跑 Qwen3-8B BF16 时，1K 高并发和 4K 长上下文都会很紧；40GB 能把 4K 做到 c=16，但 4K×32 仍然放不下。若要在 24GB 上做 4K×32，需要量化权重/KV，或者换更大显存的卡。

---

## GPU vs API：盈亏平衡

本地 GPU 的单位输出成本由「每小时租金 / 实际输出吞吐」决定。对于给定的 API 输出报价，本地 GPU 需要达到的吞吐为：

```
盈亏平衡输出 tok/s = GPU 价格 × 1,000,000 / (API 价格 × 3600)
```

按 A100 ¥3.28/小时：

| API 价格（¥/百万输出 token） | 本地需要超过的 tok/s | 1K c=1 | 1K c=8 | 1K c=32 |
|---:|---:|:---:|:---:|:---:|
| 0.5 | 1,822.2 | — | — | — |
| 1 | 911.1 | — | — | ✓ |
| 2 | 455.6 | — | ✓ | ✓ |
| 5 | 182.2 | — | ✓ | ✓ |
| 10 | 91.1 | — | ✓ | ✓ |
| 20 | 45.6 | ✓ | ✓ | ✓ |

> ✓ 表示本地 GPU 在该并发下的每百万输出 token 成本低于 API。这里只比较输出 token，没有计 API 的输入 token 费用；实际 API 往往还会收输入 token，因此这张表对本地 GPU 是偏保守的。

结论：如果 API 输出报价在 **¥1/百万 token** 量级，只有 c=32 的满负荷 A100 才能打赢；如果 API 在 **¥2/百万 token** 以上，c=8 和 c=32 都有成本优势。c=1 几乎打不赢任何低于 ¥12.46/百万的 API。

---

## 复现

### 1. 下载模型

```bash
modelscope download --model Qwen/Qwen3-8B \
  --local_dir /root/autodl-tmp/Qwen3-8B
```

> 下载大模型时建议用 `aria2c` 多连接续传，避免单连接速度塌陷；本次实验里 Qwen3-8B 的 5 个 safetensors 分片约 16.4GB。

### 2. 启动 vLLM

```bash
vllm serve /root/autodl-tmp/Qwen3-8B \
  --served-model-name qwen3-8b \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --port 8000
```

等日志出现 `Application startup complete`。如果是后台启动：

```bash
nohup vllm serve /root/autodl-tmp/Qwen3-8B \
  --served-model-name qwen3-8b \
  --dtype bfloat16 --max-model-len 8192 \
  --gpu-memory-utilization 0.9 --port 8000 \
  > /root/autodl-tmp/vllm.log 2>&1 &
```

### 3. 跑矩阵

```bash
bash scripts/run_bench.sh
```

脚本会跑 1K c=1/8/32 和 4K c=8/16，原始 vLLM result JSON 和日志写到 `results/`。

### 4. 生成 dashboard

```bash
python scripts/build_dashboard.py
```

脚本读取 `data/a100-qwen3-8b-bf16.json`，生成 `dashboard.html` 和 `data/results.csv`。只需要 Python 标准库（3.10+）；图表是内联 SVG，不依赖网络。

---

## 仓库结构

```
token-lab/
├── README.md
├── index.html                      # GitHub Pages 入口，跳转到 dashboard.html
├── dashboard.html                  # 本页可视化
├── data/
│   ├── a100-qwen3-8b-bf16.json     # 归一化后的 5 组结果
│   ├── t4-qwen2.5-0.5b-smoke.json  # T4 流程验证（不用于主图）
│   └── results.csv                 # 扁平结果表
└── scripts/
    ├── build_dashboard.py          # 生成 dashboard + CSV
    └── run_bench.sh                # vLLM benchmark 矩阵
```

打开方式：直接双击 `dashboard.html`，或启用 GitHub Pages 后访问仓库首页（`index.html` 会跳到 dashboard）。dashboard 不依赖外部 JS/CSS，离线可打开。

---

## 数据与口径

- GPU 价格：AutoDL 页面显示 **¥3.28/小时**（按量计费）。
- 成本只计算 GPU 租金，不含存储、镜像、网络、Cold start、空闲时间。
- 每个配置只跑一次；`--random-range-ratio 0.0` 固定输入长度；`--ignore-eos` 固定输出 512 token。
- 1K c=32 使用 128 个 prompts，其余配置 32 个；c=32 的 `Peak concurrent requests` 字段是客户端统计，与 `--max-concurrency` 不完全一致，本文未使用该字段。
- 4K×32 未测：KV 需求超过实际可用 138,752 tokens。
- dashboard 的图表是内联 SVG；不依赖外部网络。

### T4 流程验证

在正式跑 A100 之前，用 Tesla T4（16GB，¥0.78/小时）和 Qwen2.5-0.5B-Instruct 跑过 8 个 prompts、128 输入/64 输出的小规模 smoke test，用来验证 vLLM 服务、benchmark 和成本公式：

| 配置 | 输出 tok/s | TTFT ms | TPOT ms | ¥/百万输出 |
|---|---:|---:|---:|---:|
| T4, 0.5B, c=1 | 184.56 | 26.84 | 5.07 | ≈1.17 |
| T4, 0.5B, c=8 | 847.39 | 89.79 | 8.11 | ≈0.26 |

这组数据与 A100/8B 不可直接比较（模型、模型大小、输入输出长度都不同），只作为流水线验证，原始数据在 [`data/t4-qwen2.5-0.5b-smoke.json`](data/t4-qwen2.5-0.5b-smoke.json)。

---

## 限制

- 这是**合成随机 prompt** 的吞吐实验，不是聊天/业务 workload 的质量评估；输出固定 512 token 并忽略 EOS。
- 只测了 BF16；没有测 FP8/AWQ、RTX 4090 24GB、H100 或 API 实际计费。
- 每个配置一次采样；数字适合看趋势和数量级，不是严格的统计置信区间。
- 24GB 的显存结论是理论估算；实际结果取决于 vLLM 版本、CUDA graph、激活和碎片。
- 这是技术 benchmark，不是采购建议；真实选型还需要看模型质量、并发分布、SLO、输入/输出比例和运维成本。

---

## License

MIT。见 [LICENSE](LICENSE)。
