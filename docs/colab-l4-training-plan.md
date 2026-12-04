# Colab L4 训练计划（基于实测规格与 CU 预算）

本计划基于本机已实测的 Colab L4 环境规格与 Google AI Pro 额度，规划从零预训练（本仓库 `attention.CausalLM`）以及小模型微调（SFT / QLoRA）的分阶段实验路线，控制每次运行的 CU 消耗并保证可复现、可断点续训。

---

## 1. 硬件与额度基线（实测）

| 项目 | 实测值 | 对训练的直接影响 |
|---|---|---|
| GPU | NVIDIA L4（Ada Lovelace，**23,034 MiB / 24 GB**，CUDA 13.0） | 原生支持 **bf16**（无需 `GradScaler`），24 GB 可轻松容纳 125M 全参预训练或 7B QLoRA 微调 |
| 实测算力 | FP32 **27.1 TFLOPS** / **BF16 59.9 TFLOPS** | 开启 `bf16` + `torch.compile` + Flash SDPA 后，有效算力约 18–24 TFLOPS（MFU 30–40%） |
| CPU / 内存 / 盘 | 12 vCPU / 53 GiB RAM / 235 GiB `/content` | 可在本地磁盘缓存 GB 级 token bin 文件，不卡 I/O |
| 扣费速率 | **2.33 CU/hr**（空闲同样扣费） | 每月 200 CU（90 天滚动过期）≈ **85.8 小时 L4**；当前可用约 197.8 CU |
| 会话约束 | AI Pro 无保障后台常驻；避免 `colab ssh` | 单次运行控制在 **≤ 2–3 小时**，每 15–30 分钟落盘 Checkpoint 并同步外部存储，结束立刻 `colab stop` |

### Colab / Kaggle 高峰时段与推荐可用时段（UTC vs 北京时间）

两个平台均为全球共享资源池，高峰时段与周周期互补，排期时建议按以下窗口调度（详见 `~/llm/docs/colab-peak-hours-2026.md` 与 `~/llm/docs/kaggle-t4-queue-2026.md`）：

| 平台与机型 | 推荐可用时段（低峰） | 次选时段 | 高峰避坑时段 | 周周期规律 |
|---|---|---|---|---|
| **Colab L4 / A100**（付费 CU） | **02:00–08:00 UTC**<br>（北京 **10:00–16:00**） | **08:00–11:00 UTC**<br>（北京 **16:00–19:00**，L4/T4 仍稳） | **12:00–22:00 UTC**<br>（北京 **20:00–次日 06:00**，欧美重叠 + 北美全天） | **周末比周中更稳**；周二至周四最紧 |
| **Kaggle T4 x2**（免费 30h/周） | **06:00–10:00 UTC**<br>（北京 **14:00–18:00**） | **22:00–02:00 UTC**<br>（北京 **06:00–10:00**） | **12:00–18:00 UTC**（北京 **20:00–次日 02:00**，排队可达 1–2 小时）<br>**02:00–06:00 UTC**（北京 **10:00–14:00**，亚欧次高峰） | **周二至周四最稳**；**周六 00:00 UTC（北京 08:00）起**每周配额重置，周六日极易拥堵 |

**互补调度建议**：
- **北京时间 10:00–14:00**：优先用 **Colab L4**（正值 Colab 全天最低峰，L4 通常 15–30s 即可分配；Kaggle 此时处于次高峰）。
- **北京时间 14:00–18:00**：**双平台黄金窗口**，Colab L4 与 Kaggle T4 均处低峰；免费消融/小模型优先 Kaggle T4，24 GB / bf16 主力预训练用 Colab L4。
- **北京时间 20:00–次日 02:00**：双平台叠加高峰，尽量避免新开长训练；若 Kaggle 轮询遇 `503` 或超时，**不要重复 push**，用 `kaggle kernels status` 跟进原任务。
- **周末**：优先 **Colab L4**（避开 Kaggle 周六配额重置排队潮）。

---

## 2. 主线 A：`attention.CausalLM` 从零预训练（4 阶段）

按 Chinchilla 最优配比（$D \approx 20N$）与训练计算量 $C \approx 6ND$ 估算（基于 L4 bf16 有效算力 18–22 TFLOPS）：

| 阶段 | 模型规模 | 配置要点 | 数据与 Token 预算 | 预计耗时 | 预计消耗 | 核心目标 / 验收标准 |
|---|---|---|---|---:|---:|---|
| **Stage 0：冒烟与基线** | ~1.5M (`micro`) | `d=128, L=4, H=4, KV=2, seq=256` | 内置 / TinyStories 1M tok | 3–5 分钟 | **< 0.2 CU** | 验证 L4 bf16、`build_cached_self_attention_mask` GPU 路径、Checkpoint 续训、实测 `tok/s` 与显存峰值 |
| **Stage 1：现代栈消融** | ~15M | `d=384, L=6, H=6, KV=2, d_ff=1024, seq=512, vocab=8192` | TinyStories ~300M tok（Chinchilla） | 30–45 分钟 × 2 组 | **~2.5–3.5 CU** | ① 对比「2017 Post-LN+Sinusoidal+ReLU+MHA」vs「Pre-RMSNorm+RoPE+SwiGLU+GQA」同预算验证 PPL（闭合 ROADMAP §1.2）；② 产出流畅英文短故事生成样本 |
| **Stage 2：通用小模型** | ~50M | `d=512, L=8, H=8, KV=4, d_ff=1408, seq=1024, vocab=16384` | FineWeb-Edu 1B tok（Chinchilla） | 4–5 小时（分 2–3 段） | **~10–12 CU** | 跑通多段 `--resume` 续训、验证集 PPL 稳定下降、记录 MFU 与 tokens/s 曲线 |
| **Stage 3：125M 完整预训练（可选）** | ~125M (`small`) | `d=768, L=12, H=12, KV=4, d_ff=2048, seq=1024, vocab=32000` | FineWeb-Edu 2.5B tok（Chinchilla） | 22–26 小时（分批） | **~51–61 CU** | 仅在 Stage 1–2 接入 memmap 数据集 + Flash SDPA + `torch.compile` 后启动，作为可评测基座进入 Phase 3 |

> **总预算建议**：先用 **≤ 15 CU**（不到月度额度的 8%）完整打通 Stage 0 + Stage 1 + Stage 2，拿到全套实测数据与对比文档后，再决定是否投入 ~55 CU 跑 Stage 3。

### Stage 1 所需的 3 项加速（均已合入代码）

1. **PyTorch 原生 Flash/MemEfficient SDPA**（已实现：`--flash-attn` / `use_flash_attn=True`）：保留手写版作默认参考对照，`stage1`/`mini` 预设默认开启。
2. **`--compile` 开关**（已实现：`torch.compile(model)`）：L4（Ada 架构）上通常额外提速 **1.3×–1.6×**。
3. **预分词二进制数据管线**（已实现：`prepare_data.py` + `train.py --data-dir`）：将语料离线切分为 `train.bin` / `val.bin`（`int32`）与 `tokenizer.json`，训练时零拷贝 `memmap` 随机切片。

**Stage 1 消融参考命令（现代栈 vs 2017 原版，同数据同预算）**：
```bash
# 1. 离线预分词
python3 prepare_data.py --input tinystories.txt --out-dir data/ts --vocab-size 8192

# 2. 现代栈（Pre-RMSNorm + RoPE + SwiGLU + GQA + Weight Tying）
python3 train.py --data-dir data/ts --preset stage1 --arch modern --flash-attn --compile \
  --steps 2000 --batch-size 32 --seq-len 512 --precision bf16 --save-dir runs/s1-modern

# 3. 2017 原版基线（Post-LN + Sinusoidal + ReLU + MHA）
python3 train.py --data-dir data/ts --preset stage1 --arch classic --flash-attn --compile \
  --steps 2000 --batch-size 32 --seq-len 512 --precision bf16 --save-dir runs/s1-classic
```

---

## 3. 主线 B：L4 微调现成开源小模型（衔接 `~/llm/TODO.md`）

如果目标是在特定下游任务（如字幕校对、术语翻译、结构化抽取、领域问答）上快速得到可用模型，24 GB L4 非常适合做 **SFT / LoRA / QLoRA / DPO**：

| 方案 | 推荐基座 | 精度与方法 | 显存占用 | 典型数据量 | 预计耗时 | 预计消耗 |
|---|---|---|---|---|---:|---:|
| **全参 SFT** | 0.5B–1.5B（如 Qwen3-0.6B / 1.7B） | bf16 + grad checkpointing | ~10–18 GB | 5k–50k 条 | 0.5–2 小时 | **1.2–4.7 CU** |
| **bf16 LoRA** | 3B–4B（如 Qwen3-4B / Llama-3.2-3B） | bf16 + LoRA ($r=16\text{–}32$) | ~12–18 GB | 5k–20k 条 | 1–2 小时 | **2.3–4.7 CU** |
| **4-bit QLoRA** | 7B–8B（如 Qwen3-8B / Llama-3.1-8B） | NF4 + bf16 compute + LoRA | ~12–16 GB | 5k–20k 条 | 1.5–3 小时 | **3.5–7.0 CU** |
| **DPO 对齐** | 上述 SFT 后的 LoRA 权重 | QLoRA + DPO（TRL / Unsloth） | ~14–18 GB | 2k–10k 偏好对 | 0.5–1.5 小时 | **1.2–3.5 CU** |

> **主线 B 实测闭环（2026-12-04）**：已在 Colab L4 完成 `Qwen/Qwen3-4B` bf16 LoRA SFT（HyperFrames 代码视频 1,952 条，2 Epochs，峰值显存 **17.26 GiB**，留出集 `val_ppl 4.704 → 1.995`，结构通过率 100%，实耗 8.54 CU），详见 `~/llm/docs/small-llm-finetune-2026.md` §5。

---

## 4. Colab CLI 标准执行流程

参考 `~/llm/docs/colab-cli-2026.md`，全程走 `colab exec` / `colab run`，不用 `colab ssh`：

```bash
# 1. 开机并确认余额与 GPU
colab new -s train-l4 --gpu L4
colab usage
colab exec -s train-l4 "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"

# 2. 拉取代码并运行 Stage 0 冒烟（~3 分钟）
colab exec -s train-l4 "
git clone https://github.com/ZeroMarker/attention.git /content/attention || git -C /content/attention pull
cd /content/attention && python3 train.py \
  --preset micro --steps 200 --batch-size 32 --seq-len 256 \
  --eval-interval 50 --precision bf16 --save-dir /content/runs/stage0
"

# 3. 备份 checkpoint（建议同步到 R2 或 Google Drive，避免 VM 回收丢权重）
# rclone copy /content/runs/stage0 r2:bucket/attention/stage0

# 4. 训练结束或暂停时务必立刻释放，避免空转扣 2.33 CU/hr
colab stop -s train-l4
colab usage
```

---

## 5. 实测记录

### Stage 0 冒烟实测（2026-12-03，Kaggle Tesla T4）

> 注：当日 Colab 后端 `POST /tun/m/assign` 出现区域性 503（CLI 与网页端均无法分配），先在 Kaggle 免费 Tesla T4 完成 Stage 0 全链路验证（`markchen77/attention-stage0-smoke` v2）。

| 项目 | 实测结果 |
|---|---|
| 硬件与软件 | Tesla T4（14,911 MiB）、PyTorch 2.11.0+cu130、CUDA 13.0 |
| 自动精度 | `torch.float16` + `GradScaler`（Turing `sm_75` 自动跳过软件模拟 bf16） |
| 单元测试 | 86 passed（10.66s） |
| CUDA KV Cache | `classic` / `modern` 均 `max_diff = 7.15e-07`，`generate` 缓存/非缓存逐 token 一致 |
| 模型与配置 | `micro`（838,272 参数，Pre-RMSNorm + RoPE + SwiGLU + GQA + Weight Tying），`batch=32`，`seq_len=256`，`vocab=384` |
| 训练吞吐 / 峰值显存 | **204k–215k tok/s** / **513.2 MiB** |
| Part 1（150 步） | 8.05s，`val_loss: 0.0101 → 0.0082 → 0.0065` |
| Resume（+50 步至 200） | 2.54s，`val_loss → 0.0061`，9.66 MB checkpoint 续训正常 |

### Stage 1 消融实测（2026-12-04，Kaggle Tesla T4，TinyStories）

使用 `markchen77/attention-stage1-ablation` v1（`ZeroMarker/attention@66cbe43`），在 `TinyStoriesV2-GPT4-valid.txt` 前 6 MB（`ByteBPETokenizer` `vocab=1024`，`train=1,580,042` / `val=137,396` tokens）上，同种子（`seed=42`）、同预算（`1200 steps × 16 × 2 × 512 = 19.66M tokens`、`lr=6e-4 → 6e-5`、`--flash-attn`、T4 `fp16`）对比两套架构：

| 指标 | `modern`（Pre-RMSNorm + RoPE + SwiGLU + GQA + Tie） | `classic`（2017 Post-LN + Sinusoidal + ReLU + MHA） |
|---|---:|---:|
| 参数量 | 9,841,536 | 9,070,848 |
| 步 200 `val_ppl` | **26.30** | 56.09 |
| 步 400 `val_ppl` | **13.37** | 28.05 |
| 步 600 `val_ppl` | **11.15** | 17.29 |
| 步 1000 `val_ppl`（最佳） | **10.56**（`val_loss=2.3570`） | 12.47（`val_loss=2.5237`） |
| 步 1200 `val_ppl`（终值） | **10.73**（`train_loss=1.4672`） | 11.95（`train_loss=2.0697`） |
| 训练耗时 / 均速 | 253.1s / 77.7k tok/s | 160.4s / 122.6k tok/s |
| 峰值显存 | 1,367.6 MiB | 858.9 MiB |

**核心结论**：
- **收敛速度与质量全面胜出**：`modern` 在 **600 步（~126s）** 就达到 `val_ppl = 11.15`，按实际墙钟时间算比 `classic` 跑满 1,200 步（160s，PPL 11.95）还要快且更准，正式闭环 `ROADMAP.md` §1.2 验收标准。
- **采样生成**：两组 9M 模型从零训练 3–4 分钟后均能续写出语法通顺的英文儿童短故事（完整样本与指标归档于 `~/llm/benchmarks/results/attention-stage1-ablation-t4.json`）。
- **Stage 2 瓶颈已修复**：原纯 Python `ByteBPETokenizer.encode` 逐 100 KB 扫描 6 MB 耗时 478.3s；现已升级为**词级预切分（`\s+|\S+`）+ 唯一词计数训练 + 片段缓存**（6 MB 编码降至 **~0.2s**），同时 `prepare_data.py` 与 `train.py` 新增可选 `--backend tiktoken` 支持超大规模语料。

### Stage 2 首轮实测（2026-12-04，Colab NVIDIA L4，FineWeb-Edu，98.3M tokens）

使用 `~/llm/benchmarks/stage2_fineweb_mini.py`（`ZeroMarker/attention@12164ec`），在 `HuggingFaceFW/fineweb-edu` (`sample/10BT/000_00000.parquet`) 前 116,898 篇文档（`tiktoken gpt2`，`vocab=50257`，`train=120.0M` / `val=2.0M` tokens，数据准备仅 **68.5s**）上，训练 `mini`（**49,345,536 参数**，`d=512, L=8, H=8, KV=4, d_ff=1408, seq=1024, tie_word_embeddings=True`），开启 `bf16` + Flash SDPA + `torch.compile`，分两段验证 `--resume` 续训（`batch=16 × grad_accum=4 × seq=1024 = 65,536 tok/step`，`lr=6e-4 → 6e-5`）：

| 项目 | 实测结果 |
|---|---|
| 硬件与软件 | NVIDIA L4（22,563 MiB）、PyTorch `2.14.1+cu130`、CUDA `13.0` |
| 实耗额度 | **1.59 CU**（`197.85 → 196.26 CU`，含下载与 565 MB checkpoint 回传，训练结束后即刻 `colab stop`） |
| 吞吐与 MFU | 稳态 **54.4k–54.6k tok/s**；全流程均速 **51.6k tok/s**（含 `torch.compile` 首次编译与周期性验证），有效算力 **15.27 TFLOPS**（实测 **25.5% MFU**，稳态约 **27.0% MFU**） |
| 峰值显存 | **12,724.4 MiB**（占 22.5 GiB 的 56%，仍有余量支持更大 batch 或 125M 模型） |
| Segment 1（0 → 1,000 步，65.5M tok） | 1,282.8s，`val_loss: 7.0560 → 5.7197 → 5.1195 → 4.8978`（`val_ppl: 1159.80 → 133.99`），`gnorm: 0.34–0.44` |
| Segment 2（`--resume` 1,000 → 1,500 步，+32.8M tok） | 623.1s，`val_loss: 4.8978 → 4.8678 → 4.7865 → 4.7426`（`val_ppl: 133.99 → 114.73`），续训无缝衔接 |
| 产物归档 | 完整曲线与样本：`~/llm/benchmarks/results/attention-stage2-mini-l4.json` / `.jsonl`；本地续训权重：`runs/stage2_mini/checkpoint.pt`（565 MB） |

**结论与下一步**：
- **Stage 2 工程链路全通**：单卡 L4 上 50M 模型 `bf16` + Flash SDPA + `torch.compile` + FineWeb-Edu `int32 memmap` + 多段 `--resume` 全部跑通，训练极其稳定（全程无 NaN/尖刺，`gnorm` 维持在 `0.34–0.44`）。
- **继续推向 Chinchilla 1B token**：当前仅消耗 **98.3M tokens**（约 Chinchilla 目标 1B tokens 的 10%，且 50k 词表在通用百科语料上前期主要收敛词频与基础句法，尚未完全展开事实知识）；后续可直接加载本地 `runs/stage2_mini/checkpoint.pt` 再跑 2–3 段（约 4–5 小时 / ~10 CU）推至 1B tokens，预期 `val_ppl` 可进一步降至 ~25–35。
- **已合入的下一轮加速优化（`7806f92`，91 tests passed）**：
  1. `pad_id=-100` + `use_flash_attn=True` 自动走 PyTorch SDPA `is_causal=True, attn_mask=None` + 原生 `enable_gqa=True` 零拷贝快路径，解锁 FlashAttention-2 并避免把 `<|endoftext|>` 当 padding 屏蔽；
  2. `train.py` 新增 `--lr-max-steps` 与 `--pad-id`，跨段 `--resume` 保持全局单调余弦退火。

### Stage 2 v2 深化实测（2026-12-04，Colab NVIDIA L4，FineWeb-Edu，327.7M tokens）

基于 `ZeroMarker/attention@71a7a07`（启用上述 FlashAttention `is_causal=True` + 原生 GQA + `pad_id=-100` + `--lr-max-steps 5000`），在 FineWeb-Edu 前 342,012 篇文档（`train=350.0M` / `val=2.0M` tokens，准备耗时 169.8s）上训练同款 49.35M `mini` 模型共 **5,000 步 / 327.7M tokens**（分两段 `0→2500` + `--resume 2500→5000`），与 v1 直接对比：

| 指标 | Stage 2 v1（98.3M tok，显式 mask） | **Stage 2 v2（327.7M tok，Flash `is_causal` + 原生 GQA）** | 变化 |
|---|---:|---:|---|
| 稳态吞吐 | 54.5k tok/s | **59.1k–59.4k tok/s** | **+8.6%** |
| 全程均速 / 有效算力 / MFU | 51.6k tok/s / 15.27 TFLOPS / 25.5% | **57.8k tok/s / 17.12 TFLOPS / 28.6%**（稳态 **29.2%**） | **+12.1% 均速 / +3.1pp MFU** |
| 峰值显存 | 12,724.4 MiB | **12,560.5 MiB** | **-164 MiB** |
| 步 1,500（98.3M tok）`val_ppl` | 114.73（`val_loss=4.7426`） | **73.62**（`val_loss=4.2989`） | **-41.1 PPL**（`pad_id=-100` + 未过早衰减 LR） |
| 最终 `val_loss` / `val_ppl` | 4.7426 / 114.73 | **3.8666 / 47.78**（Segment 1 2500 步 `58.13` → Segment 2 5000 步 `47.78`） | 跨段余弦学习率严格单调（`3.48e-4 → 6.00e-5`） |
| 实耗额度 / 耗时 | 1.59 CU / 1,906s | **4.26 CU**（`196.26 → 192.00 CU`）/ 5,665s | 本地权重：`runs/stage2_mini_v2/checkpoint.pt`（565 MB） |

> 完整指标与曲线归档于 `~/llm/benchmarks/results/attention-stage2-mini-v2-l4.json` / `.jsonl`。

### Stage 3 基线实测（2026-12-04，Colab NVIDIA L4，114.1M `small`，131.1M tokens）

基于 `ZeroMarker/attention@c7c9443`（新增 GPT-2/LLaMA 风格 `N(0, 0.02)` + 残差投影 `1/√(2L)` 缩放初始化 + RoPE 关闭 `√d_model` 嵌入乘子），在 FineWeb-Edu 160M 分片（`pad_id=-100`）上训练 `small`（**114,138,624 参数**，`d=768, L=12, H=12, KV=4, d_ff=2048, seq=1024, vocab=50257`，非嵌入主干占比 **66.2%**），`batch=8 × grad_accum=8 × seq=1024 = 65,536 tok/step`，分两段（`0→1200` + `--resume 1200→2000`，`--lr-max-steps 2000`）：

| 项目 | 实测结果 | 与 Stage 2 v2（49.35M）同预算对照 |
|---|---|---|
| 吞吐与 MFU | 稳态 **34.0k–34.2k tok/s**；均速 **32.8k tok/s**（**22.47 TFLOPS / 37.5% MFU**，稳态 **39.0% MFU**） | MFU 从 28.6% 跃升至 **37.5%–39.0%**（+9–10pp） |
| 峰值显存 | **9,151.5 MiB**（仅占 L4 22.5 GiB 的 40.6%） | 反而低于 50M（12.56 GiB，因微批 `batch=8` 减半 50k logits 缓存） |
| 步 1,000（65.5M tok）`val_ppl` | **75.60**（`val_loss=4.3254`） | 领先 50M v2（`95.30`）**19.7 PPL** |
| 步 2,000（131.1M tok）`val_ppl` | **54.96**（`val_loss=4.0065`，Segment 1 `67.37` → Segment 2 `54.96`） | 领先 50M v2 同 2,000 步（`63.94`）**9.0 PPL** |
| 实耗额度 / 耗时 | **3.15 CU**（`191.77 → 188.62 CU`）/ 3,995s | 本地权重：`runs/stage3_small/checkpoint.pt`（~1.3 GB） |

> 完整指标与曲线归档于 `~/llm/benchmarks/results/attention-stage3-small-l4.json` / `.jsonl`。

#### 当前产物智能水平评估（Stage 3 114.1M，131.1M tokens）

在本地 CPU 上以干净英文 prompt（`temperature=0.7, top_k=40, top_p=0.9`，注意 GPT-2 BPE prompt 末尾不留孤立空格）抽样评估：

- **定位**：**早期预训练英文续写基座（Early-Pretrained Base LM）**。
- **已具备能力**：基本英文主谓宾句法、标点与换行分段自然；具备弱主题联想（如 `Photosynthesis` → `oxygen/nutrients`，`Earth/Sun` → `planet/atmosphere`）。
- **明显短板**：几乎无可靠事实知识（会出现明显胡说）、约 30–50 tokens 后易陷入复读循环；纯 FineWeb-Edu 英文续写基座，未经 SFT 对话微调，不具备指令跟随、推理与中文能力。
- **原因与基线对照**：114M 模型的 Chinchilla 最优需约 **2.3B tokens**（GPT-2 Small 124M 用了 10B–40B tokens，典型 `val_ppl ~18–25`）；当前 131.1M tokens 仅占 Chinchilla 目标的 **5.7%**，距离涌现可靠常识还差约 20× 数据量。
- **Checkpoint 兼容性备注**：`c7c9443` 将 RoPE 路径的 `TokenEmbedding` 改为 `scale=False`（去掉 `√d_model` 乘子）；因此 `c7c9443` 之前训练的 Stage 2 权重（`runs/stage2_mini*`）需在 `scale=True` 下加载，Stage 3 及之后权重均与当前代码完全一致。

---

## 6. 记录与复盘清单（每次运行必填）

每次 L4 实验结束后，将以下指标整理进实验记录文档：
- **环境与成本**：日期、PyTorch/CUDA 版本、会话起止 `colab usage` 差值（实耗 CU）。
- **吞吐与显存**：`tokens/s`、`torch.cuda.max_memory_allocated()` 峰值显存、估算 MFU。
- **质量指标**：train/val loss 曲线、最终验证集 PPL、固定 prompt 贪心/采样生成样本（对比训练前后）。
- **结论与下一步**：是否达到当前阶段验收标准，以及下一阶段的超参/数据调整。
