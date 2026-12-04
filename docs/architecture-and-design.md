# 架构与技术选择说明

本文档系统记录 `attention` 仓库的**核心架构设计、关键技术选型、实测验证依据，以及当前已知权衡与后续演进方向**。

---

## 1. 设计目标与原则

本仓库在设计上同时兼顾两个目标：

1. **教学可读性**：所有核心模块（注意力、RoPE、RMSNorm、SwiGLU、KV Cache、Byte-level BPE）均以显式 PyTorch 张量运算从零实现，不黑盒调用 `torch.nn.Transformer`，方便逐行对照论文。
2. **现代 LLM 工程实用性**：同一套代码可直接跑通单卡 GPU 预训练（`bf16`/`fp16` AMP、Flash SDPA、`torch.compile`、`int32 memmap` 分片、多段 `--resume` 续训）与低延迟增量推理（KV Cache + 确定性采样），并通过 91 项单元测试锁死数值等价性。

---

## 2. 整体架构与模块复用

仓库同时提供两个模型家族，共享同一份不可变配置 `TransformerConfig`（[config.py](../attention/config.py)）：

| 类 | 范式 | 适用场景 | 默认配置风格 |
|---|---|---|---|
| `Transformer` | Encoder–Decoder（Vaswani et al., 2017） | 机器翻译、摘要等 seq2seq 参考实现 | Post-LN + Sinusoidal + ReLU + MHA |
| `CausalLM` | Decoder-only（GPT / LLaMA 路线） | 自回归预训练与文本生成（主线） | 通过预设开启现代栈（`.micro()` / `.stage1()` / `.mini()` / `.small()`） |

```mermaid
flowchart LR
    T["tokens (B, S)"] --> E["TokenEmbedding"]
    E -->|"sinusoidal"| PE["PositionalEncoding (offset)"]
    E -->|"rope"| DR["Dropout + RotaryEmbedding(offset)"]
    PE --> B["Encoder Stack (N x EncoderLayer)"]
    DR --> B
    B -->|"pre_norm=True"| FN["Final RMSNorm"]
    B -->|"pre_norm=False"| OP["Output Linear (tied optional)"]
    FN --> OP
    OP --> L["logits (B, S, V)"]
```

### 为什么 `CausalLM` 复用 `EncoderLayer` 与 `Encoder`？
一个 Decoder-only Transformer Block 在参数结构上**完全等价于** Encoder Block（Self-Attention + FFN），二者的唯一差异在于 Self-Attention 是否受因果约束。本仓库将因果约束完全收敛在注意力掩码 / `is_causal` 参数中，使 `CausalLM` 直接复用 [EncoderLayer](../attention/encoder.py) 与 `Encoder` 堆叠，避免维护两套几乎相同、容易漂移的层实现。

---

## 3. 模型层核心技术选择

| 模块 | 当前选择 | 替代方案 | 选择理由与实现细节 |
|---|---|---|---|
| **归一化** | **Pre-RMSNorm + Final RMSNorm**（[norm.py](../attention/norm.py)） | 2017 Post-LayerNorm | 残差主干梯度直通，大 LR 下更稳；去掉均值中心化与偏置项减少访存；前向统一转 `fp32` 计算均方根再转回原 dtype，防止 `fp16`/`bf16` 下溢。 |
| **位置编码** | **RoPE**（`theta=10000`，[embeddings.py](../attention/embeddings.py)） | 固定 Sinusoidal / 可学习绝对位置 | 相对位置直接通过旋转矩阵注入 Q/K 点积；`cos_cached`/`sin_cached` 注册为 `persistent=False` buffer，按 `offset=past_len` 切片与 KV Cache 天然对齐。 |
| **FFN 激活** | **SwiGLU（无 bias）**（[feedforward.py](../attention/feedforward.py)） | ReLU / GELU 两层 MLP | 门控双路 `w_down(silu(w_gate(x)) * w_up(x))` 表达力显著优于两层 ReLU；通过将 `d_ff` 设为约 `2.67–2.75 × d_model`（如 `512 → 1408`）保持总参数量与 4× ReLU 相当。 |
| **多头注意力** | **GQA**（`n_kv_head < n_head`，[attention.py](../attention/attention.py)） | 标准 MHA / MQA | 多个 Q 头共享一组 K/V 头（如 `mini` 8Q/4KV、`stage1` 6Q/2KV），线性缩减推理 KV Cache 显存与带宽；训练/推理时自动探测 PyTorch `enable_gqa=True` 实现零拷贝，旧版本自动回退 `repeat_interleave`。 |
| **FlashAttention 快路径** | **`F.scaled_dot_product_attention`** + `is_causal=True`（[attention.py](../attention/attention.py)、[causal.py](../attention/causal.py)） | 手写显式 `QK^T` / 显式 `(B,1,S,S)` 布尔 mask | 保留手写版作为数值对照默认项；在 `use_flash_attn=True` 且 `pad_id < 0`（packed 无 padding 预训练）时，跳过构造 `(B,1,S,S)` 掩码并直接传 `attn_mask=None, is_causal=True`，触发 PyTorch FlashAttention-2 内核（零 CPU-GPU 同步，完全兼容 `torch.compile`）。 |
| **权重共享** | **`tie_word_embeddings=True`**（[causal.py](../attention/causal.py)） | 独立输入/输出词表矩阵 | 小模型词表参数占比极高，共享 `token_embedding` 与 `output_proj` 在 `mini`（50k 词表）上直接节省 **25.73M 参数**。 |
| **KV Cache 与解码** | 每层缓存 `(B, n_kv_head, S, d_k)` + 确定性采样（[causal.py](../attention/causal.py)） | 全前缀重算 / 纯贪心 | 增量解码复杂度从 $O(T \cdot S^2)$ 降至 $O(T \cdot S)$（CPU 实测 256 prompt 下提速 **14.2×–14.6×**）；`generate()` 支持 `temperature / top_k / top_p / seed`，并在 `pad_id < 0` 时自动用 `eos_id` 填充已结束样本，防止嵌入表负索引越界。 |

---

## 4. 数据、分词与训练工程选择

### 4.1 双轨分词器设计
- **自研 `ByteBPETokenizer`**（[tokenizer.py](../attention/tokenizer.py)）：零外部依赖、纯 Python 实现字节级 BPE，保证任意 Unicode 文本无损往返；经**词级预切分（`\s+|\S+`）+ 唯一词频合并 + 片段编码缓存**优化后，6 MB 语料编码从 478s 降至 **~0.2s**，适合小语料教学与自包含实验。
- **外部 `tiktoken` 后端**（[prepare_data.py](../prepare_data.py)）：面向百兆至十亿 token 预训练语料（如 FineWeb-Edu），Rust 后端在 Colab L4 上 **68.5s** 完成 116,898 篇文档（122M tokens）分词；`meta.json` 将 `pad_id` 设为 **`-100`**，避免将文档分隔符 `<|endoftext|>`（50256）误当作 padding 屏蔽。

### 4.2 零拷贝数据管线
`prepare_data.py` 将语料离线序列化为原始 `int32` 二进制分片（`train.bin` / `val.bin`），`train.py` 通过 `torch.from_file(..., dtype=torch.int32)` 内存映射读取：启动无内存拷贝峰值，随机切片零 I/O 阻塞。

### 4.3 优化器、混合精度与续训机制
- **解耦 AdamW**（[train.py](../train.py)）：仅对 `ndim >= 2` 的权重矩阵施加 `weight_decay=0.1`，排除 RMSNorm/LayerNorm 与 bias；`betas=(0.9, 0.95)`。
- **硬件自适应混合精度**：检测 CUDA 架构能力——Ampere/Ada 及以上（`sm_80+`，如 L4/A100）自动使用原生 **`bf16`**（免 `GradScaler`）；Turing（`sm_75`，如 T4）自动回退 **`fp16 + GradScaler`**，避免软件模拟 bf16 降速。
- **跨段单调余弦调度**：通过 `--lr-max-steps` 固定全局训练总步数，支持按 Colab 会话时长分多段 `--resume` 续训而无 LR 跳变。
- **结构化可观测性**：每个 `eval_interval` 记录 `step / lr / train_loss / val_loss / val_ppl / grad_norm / tok_per_sec` 到 stdout 与 `metrics.jsonl`，同步落盘 `checkpoint.pt`。

---

## 5. 实测验证汇总（Stage 0 → Stage 2）

完整过程与成本记录见 [colab-l4-training-plan.md](colab-l4-training-plan.md)。

| 阶段 | 硬件 | 模型与配置 | 数据与 Token 预算 | 核心实测指标 | 验证结论 |
|---|---|---|---|---|---|
| **Stage 0 冒烟** | Kaggle T4 (15 GB) | `micro`（0.84M，现代栈，`fp16`） | 内置语料，200 步（150 + 50 `--resume`） | **204k–215k tok/s**，峰值显存 **513 MiB**，KV Cache 误差 `7.15e-7` | 全链路 GPU 训练、缓存推理与续训打通 |
| **Stage 1 架构消融** | Kaggle T4 (15 GB) | `stage1`（9.84M `modern` vs 9.07M `classic`，`fp16` + Flash SDPA） | TinyStories 6 MB，1,200 步 / 19.7M tok | `modern` 最佳 **`val_ppl 10.56`**（600 步即 11.15）vs `classic` **11.95** | 现代栈在同预算与同墙钟时间下全面胜出，闭环 ROADMAP §1.2 |
| **Stage 2 通用小模型（v1 → v2）** | Colab L4 (22.5 GB) | `mini`（49.35M，`vocab=50257`，`bf16` + Flash `is_causal` + 原生 GQA + `torch.compile`） | FineWeb-Edu 350M 分片，5,000 步 / 327.7M tok（2,500 + 2,500 `--resume`） | 均速 **57.8k tok/s**（稳态 **59.4k**，**28.6%–29.2% MFU**，较 v1 提速 +12%），显存 **12.56 GiB**，`val_ppl 411.0 → 47.78`，实耗 **4.26 CU** | Flash `is_causal` + 原生 GQA + `--lr-max-steps` 跨段单调续训全部实测生效 |
| **Stage 3 114M 基线** | Colab L4 (22.5 GB) | `small`（114.1M，`d=768, L=12`，现代残差缩放初始化 + Flash `is_causal` + 原生 GQA） | FineWeb-Edu 160M 分片，2,000 步 / 131.1M tok（1,200 + 800 `--resume`） | 均速 **32.8k tok/s**（稳态 **34.0k**，**37.5%–39.0% MFU**），显存仅 **9.15 GiB**，`val_ppl 324.2 → 54.96`，实耗 **3.15 CU** | 12 层主干占比 66.2% 使 MFU 突破 39%，同 2,000 步领先 50M 模型 9.0 PPL |

---

## 6. 已知权衡与后续演进

1. **小模型词表参数占比**：在 Stage 2 的 49.35M `mini` 模型中，`vocab=50257 × d_model=512` 的共享嵌入层占 **25.73M（52.1%）**，8 层 Transformer 主干仅占 **23.6M**，大分类头也贡献了显著显存与算力开销。后续若固定用 GPT-2 50k 词表，建议扩展至 `125M`（`small`: `d=768, L=12`）或加深至 `L=12` 提升非嵌入参数占比；若保持 50M 规模，可用 `16k–32k` 词表换取更高表征密度。
2. **Embedding 缩放与初始化（已升级，Stage 3 验证）**：现代栈 `CausalLM`（`pre_norm=True` / `pos_encoding="rope"`）已于 `c7c9443` 切换为 GPT-2/LLaMA 风格 `N(0, 0.02)` + 残差输出投影（`w_o`、`w_down`）按 `1 / sqrt(2 * n_layers)` 缩放，并关闭 `sqrt(d_model)` 嵌入乘子；2017 Classic Post-LN + Sinusoidal 路径保留原版 Xavier uniform 与 `sqrt(d_model)` 缩放。注意 `c7c9443` 之前训练的 RoPE checkpoint 依赖旧的 `scale=True` 行为，跨版本加载需保持一致。
3. **注意力投影偏置一致性**：`MultiHeadAttention` 的 `w_q/w_k/w_v/w_o` 目前默认 `bias=True`，与无 bias 的 `SwiGLU` / `RMSNorm` 略有差异；后续可新增配置项统一为无 bias 现代风格。
4. **规模化路径**：单卡 L4 已覆盖 50M–125M 全参预训练；进一步扩展需引入文档边界 packing mask（防止跨文档注意力泄漏）、DDP/FSDP 分布式训练（ROADMAP §2.5）以及下游评测与对齐流程（Phase 3）。
