# Transformer 技术演进与核心论文整理（2017–2026）

本文档梳理自 2017 年 *Attention Is All You Need* 以来，Transformer 在**架构范式、微观组件、预训练工程、后训练对齐、推理范式与部署加速**六条主线上的核心演进，并将关键技术直接映射到本仓库（`~/attention`）的实现与 [ROADMAP.md](../ROADMAP.md)。

---

## 演进总览

```mermaid
flowchart LR
    T["2017 Transformer\n(Encoder-Decoder)"] --> Enc["2018 BERT\n(Encoder-only)"]
    T --> Dec["2018-2020 GPT-1/2/3\n(Decoder-only + Scaling)"]
    T --> Seq["2019 T5\n(Seq2Seq 统一)"]
    Dec --> Mod["2021-2023 现代架构收敛\nPre-RMSNorm + RoPE + SwiGLU + GQA\n(LLaMA / Mistral)"]
    Mod --> Eff["2022-2024 系统与稀疏化\nFlashAttention + MoE + MLA\n(Mixtral / DeepSeek-V2/V3)"]
    Mod --> Post["2022-2024 后训练与对齐\nInstructGPT -> LoRA/QLoRA -> DPO"]
    Eff --> Reason["2024-2026 推理扩展与 RLVR\nCoT -> GRPO -> DeepSeek-R1\nTest-Time Compute"]
    Post --> Reason
```

### 2017 原版 Transformer vs 现代 LLM 对照

| 维度 | 2017 原版 Transformer | 现代主流 LLM（LLaMA / Qwen / DeepSeek 等） | 本仓库对应实现 |
|---|---|---|---|
| 架构范式 | Encoder–Decoder | Decoder-only（Causal LM） | `attention/transformer.py` & `attention/causal.py` |
| 归一化位置与方式 | Post-LN (`LayerNorm`) | **Pre-RMSNorm**（+ 末尾 `final_norm` / QK-Norm） | `attention/norm.py` (`RMSNorm`), `pre_norm=True` |
| 位置编码 | 固定正弦波（Sinusoidal） | **RoPE** + 长上下文外推（NTK / YaRN） | `attention/embeddings.py` (`RotaryEmbedding`) |
| 前馈网络（FFN） | 两层 MLP + ReLU | **SwiGLU**（三矩阵门控 MLP）或 **MoE** | `attention/feedforward.py` (`activation="swiglu"`) |
| 注意力与 KV Cache | 标准 MHA | **GQA** / **MLA** / 滑动窗口（SWA） | `attention/attention.py` (`n_kv_head`) |
| 词表与输出层 | 独立或共享 | **Weight Tying**（小模型常见）+ Byte-level BPE | `tie_word_embeddings=True`, `attention/tokenizer.py` |
| 算子与显存优化 | 显式 $O(S^2)$ 矩阵 | **FlashAttention** + **PagedAttention** | 待扩展（ROADMAP §2.5 / §4.2） |

---

## 一、架构范式分叉（2017–2020）

Transformer 诞生后迅速分化为三条路线，最终在大规模语言模型上收敛至 **Decoder-only**：

1. **Encoder–Decoder（原版路线）**
   - 双向编码源序列 + 自回归解码目标序列，天然适合翻译、摘要等 seq2seq 任务。
   - **Vaswani et al. (2017)**, *Attention Is All You Need* — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
   - **Raffel et al. (2019)**, *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)* — [arXiv:1910.10683](https://arxiv.org/abs/1910.10683)
2. **Encoder-only（表征学习路线）**
   - 仅保留编码器与 Masked Language Modeling（MLM），在分类、抽取、检索嵌入（Embedding）领域统治多年，至今仍是向量检索/重排模型主力。
   - **Devlin et al. (2018)**, *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* — [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
   - **Liu et al. (2019)**, *RoBERTa: A Robustly Optimized BERT Pretraining Approach* — [arXiv:1907.11692](https://arxiv.org/abs/1907.11692)
3. **Decoder-only（生成与通用智能路线，最终胜出）**
   - 仅保留因果自注意力与 Next-Token Prediction；参数效率高、任务统一为条件续写、天然适配 KV Cache 增量推理，并在规模放大后涌现出 In-Context Learning（少样本上下文学习）。
   - **Radford et al. (2018/2019)**, *Improving Language Understanding by Generative Pre-Training (GPT-1)* / *Language Models are Unsupervised Multitask Learners (GPT-2)*
   - **Brown et al. (2020)**, *Language Models are Few-Shot Learners (GPT-3)* — [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)

---

## 二、核心组件演进（微观结构）

### 2.1 归一化：Post-LN → Pre-LN → RMSNorm → QK-Norm
- **问题**：Post-LN（`LN(x + Sublayer(x))`）在深层网络中梯度容易不稳定，高度依赖精细 Warmup；LayerNorm 的均值中心化计算也有额外开销。
- **演进**：
  - **Pre-LN**：将 Norm 移到子层输入前（`x + Sublayer(LN(x))`），残差主干保持恒等通路，深层训练显著稳定。
    - **Xiong et al. (2020)**, *On Layer Normalization in the Transformer Architecture* — [arXiv:2002.04745](https://arxiv.org/abs/2002.04745)
  - **RMSNorm**：去掉均值中心化与偏置项，只按均方根缩放，效果持平且更快。
    - **Zhang & Sennrich (2019)**, *Root Mean Square Layer Normalization* — [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
  - **QK-Norm**：对 Query/Key 投影后再做归一化，抑制超大模型训练中的注意力 logits 爆炸（ViT-22B、Gemma 2、Qwen3 等采用）。
    - **Dehghani et al. (2023)**, *Scaling Vision Transformers to 22 Billion Parameters* — [arXiv:2302.05442](https://arxiv.org/abs/2302.05442)

### 2.2 位置编码：Sinusoidal → ALiBi → RoPE → 长上下文外推
- **问题**：绝对位置编码在推理超过训练长度时泛化差，且难以在注意力点积中直接表达相对距离。
- **演进**：
  - **ALiBi**：不在输入加位置向量，而在注意力分数上直接减线性距离惩罚。
    - **Press et al. (2021)**, *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation* — [arXiv:2108.12409](https://arxiv.org/abs/2108.12409)
  - **RoPE（当前事实标准）**：通过二维旋转矩阵把绝对位置注入 $Q, K$，使内积 $q_m^\top k_n$ 自然只依赖相对位置 $m-n$，且与 KV Cache 完美兼容。
    - **Su et al. (2021)**, *RoFormer: Enhanced Transformer with Rotary Position Embedding* — [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
  - **长上下文扩展（32K → 128K → 1M+）**：通过调整 RoPE 基频 $\theta$（如 ABF / NTK-aware）与分频插值实现长窗扩展。
    - **Peng et al. (2023)**, *YaRN: Efficient Context Window Extension of Large Language Models* — [arXiv:2309.00071](https://arxiv.org/abs/2309.00071)

### 2.3 前馈网络：ReLU → GELU → SwiGLU
- **问题**：ReLU 在负半轴截断存在死神经元；同等参数量下门控线性单元（GLU）表达力更强。
- **演进**：
  - **GELU**：GPT-2/BERT 时代标配。
    - **Hendrycks & Gimpel (2016)**, *Gaussian Error Linear Units (GELUs)* — [arXiv:1606.08415](https://arxiv.org/abs/1606.08415)
  - **SwiGLU**：$\text{FFN}(x) = W_{\text{down}}(\text{SiLU}(W_{\text{gate}} x) \odot W_{\text{up}} x)$，为保持总参数量近似，隐藏维通常从 $4d$ 调为 $\frac{8}{3}d$（对齐到 64/128 倍数）。
    - **Shazeer (2020)**, *GLU Variants Improve Transformer* — [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)

### 2.4 注意力与 KV Cache 压缩：MHA → MQA → GQA → MLA / 混合架构
- **问题**：长序列自回归解码受限于 **KV Cache 显存占用与带宽瓶颈**（Memory-bound），MHA 每个头都要缓存独立 $K, V$。
- **演进**：
  - **MQA（Multi-Query Attention）**：所有 Query 头共享 1 组 $K, V$，显存降为 $1/H$，但质量略有损失。
    - **Shazeer (2019)**, *Fast Transformer Decoding: One Write-Head is All You Need* — [arXiv:1911.02150](https://arxiv.org/abs/1911.02150)
  - **GQA（Grouped-Query Attention，当前开源标配）**：将 $H$ 个 Query 头分为 $G$ 组共享 $K, V$（$1 < G < H$），在质量与 KV Cache 带宽间取得最佳平衡。
    - **Ainslie et al. (2023)**, *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* — [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
  - **SWA（Sliding Window Attention）**：每层只看局部窗口，靠多层堆叠扩大感受野（Mistral 7B、Gemma 2/3）。
    - **Jiang et al. (2023)**, *Mistral 7B* — [arXiv:2310.06825](https://arxiv.org/abs/2310.06825)
  - **MLA（Multi-Head Latent Attention）**：将 $K, V$ 联合低秩压缩到潜向量 $c^{KV}$ 中缓存，推理时通过矩阵吸收避免显式展开，KV Cache 比 GQA 再降数倍且效果不降。
    - **DeepSeek-AI (2024)**, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* — [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
  - **状态空间模型与线性/混合注意力**：尝试突破 $O(S^2)$ 复杂度，近年趋势是「线性注意力/SSM + 局部/全局标准 Attention」混合堆叠。
    - **Gu & Dao (2023)**, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* — [arXiv:2312.00752](https://arxiv.org/abs/2312.00752)

### 2.5 稀疏化：Dense → MoE（Mixture of Experts）
- **问题**：稠密模型每次前向激活全部参数，参数量与单 token 算力强耦合。
- **演进**：将 FFN 替换为多个专家 + 门控路由（Top-k 激活），实现「大总参、小激活参」。
  - **Fedus et al. (2021)**, *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity* — [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
  - **Jiang et al. (2024)**, *Mixtral of Experts* — [arXiv:2401.04088](https://arxiv.org/abs/2401.04088)
  - **Dai et al. (2024)**, *DeepSeekMoE: Towards Ultimate Expert Specialization* — [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)（细粒度专家 + 共享专家）
  - **DeepSeek-AI (2024)**, *DeepSeek-V3 Technical Report* — [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)（无辅助损失负载均衡 + Multi-Token Prediction + FP8 混合精度训练）

### 2.6 开源现代架构标杆
- **Touvron et al. (2023)**, *LLaMA* — [arXiv:2302.13971](https://arxiv.org/abs/2302.13971)（确立 Pre-RMSNorm + RoPE + SwiGLU 开源范式）
- **Touvron et al. (2023)**, *Llama 2* — [arXiv:2307.09288](https://arxiv.org/abs/2307.09288)（引入 GQA + RLHF 系统工程）
- **Meta AI (2024)**, *The Llama 3 Herd of Models* — [arXiv:2407.21783](https://arxiv.org/abs/2407.21783)（15T tokens 过训练 + 128K 词表 + 大规模数据管线）

---

## 三、缩放定律、分词与训练系统

### 3.1 Scaling Laws 与过训练
- **Kaplan et al. (2020)**, *Scaling Laws for Neural Language Models* — [arXiv:2001.08361](https://arxiv.org/abs/2001.08361)：首次系统刻画 Loss 与参数量 $N$、数据量 $D$、算力 $C$ 的幂律关系。
- **Hoffmann et al. (2022)**, *Training Compute-Optimal Large Language Models (Chinchilla)* — [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)：修正配比，提出**训练算力最优约为 $D \approx 20 N$**（每 1B 参数配 ~20B tokens）。
- **推理最优过训练（Over-training）**：LLaMA / Qwen / Gemma 等小模型（0.5B–8B）有意把数据拉到 $100N\text{–}2000N$，牺牲一次性训练成本换取极低推理成本下的强能力。

### 3.2 分词器（Tokenizer）
- **Sennrich et al. (2016)**, *Neural Machine Translation of Rare Words with Subword Units (BPE)* — [arXiv:1508.07909](https://arxiv.org/abs/1508.07909)
- **Kudo & Richardson (2018)**, *SentencePiece* — [arXiv:1808.06226](https://arxiv.org/abs/1808.06226)
- 现代趋势：**Byte-level BPE**（无 `<unk>`，多语言友好）+ 词表从 32K 扩大到 100K–150K+（显著提升中/日/韩及代码压缩率）。

### 3.3 训练算子与分布式并行
- **IO 感知精确注意力**：通过分块计算（Tiling）与反向重计算，把注意力显存从 $O(S^2)$ 降到 $O(S)$ 并大幅减少 HBM 读写。
  - **Dao et al. (2022)**, *FlashAttention* — [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
  - **Dao (2023)**, *FlashAttention-2* — [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
  - **Shah et al. (2024)**, *FlashAttention-3* — [arXiv:2407.08608](https://arxiv.org/abs/2407.08608)（Hopper 异步与 FP8）
- **显存分片与 3D 并行**：
  - **Rajbhandari et al. (2020)**, *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* — [arXiv:1910.02054](https://arxiv.org/abs/1910.02054)（DeepSpeed ZeRO / PyTorch FSDP 的理论基础）
  - **Shoeybi et al. (2019)**, *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* — [arXiv:1909.08053](https://arxiv.org/abs/1909.08053)

---

## 四、后训练、微调与推理范式（2021–2026）

1. **参数高效微调（PEFT）**：冻结基座权重，只训练低秩旁路矩阵，使单卡消费级 GPU（如 T4 / L4）微调 7B–14B 模型成为可能。
   - **Hu et al. (2021)**, *LoRA: Low-Rank Adaptation of Large Language Models* — [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
   - **Dettmers et al. (2023)**, *QLoRA: Efficient Finetuning of Quantized LLMs* — [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)（4-bit NormalFloat + 双重量化 + 分页优化器）
2. **指令微调与对齐（SFT → RLHF → DPO）**：
   - **Ouyang et al. (2022)**, *Training language models to follow instructions with human feedback (InstructGPT)* — [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)（确立 SFT + Reward Model + PPO 三阶段范式）
   - **Rafailov et al. (2023)**, *Direct Preference Optimization (DPO)* — [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)（去掉显式 Reward Model 与 PPO，用闭式分类损失直接优化偏好对）
3. **思维链、可验证强化学习（RLVR）与测试时扩展**：
   - **Wei et al. (2022)**, *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* — [arXiv:2201.11903](https://arxiv.org/abs/2201.11903)
   - **Shao et al. (2024)**, *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* — [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)（提出 **GRPO**，用组内相对奖励替代 Critic 网络，大幅降低 RL 显存）
   - **DeepSeek-AI (2025)**, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* — [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)（验证纯 RL / 冷启动 + RLVR 激发长思维链与自我反思，并将推理能力蒸馏给 1.5B–32B 小模型）

---

## 五、高效推理与部署加速

- **KV Cache 显存管理**：借操作系统虚拟内存分页思想消除碎片，支撑 Continuous Batching。
  - **Kwon et al. (2023)**, *Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)* — [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- **投机解码（Speculative Decoding）**：用极小草稿模型一次提出多个 token，大模型单次前向并行校验，在**数学上严格无损**的前提下提速 2×–3×。
  - **Leviathan et al. (2022)**, *Fast Inference from Transformers via Speculative Decoding* — [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
- **模型量化（W4A16 / W8A8 / FP8）**：
  - **Frantar et al. (2022)**, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* — [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
  - **Xiao et al. (2022)**, *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* — [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)
  - **Lin et al. (2023)**, *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* — [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)

---

## 六、与本仓库代码对照

按「先跑通原版 → 再升级现代组件 → 再理解训练与部署」的顺序，推荐对照阅读：

| 论文 / 技术 | 本仓库文件 | 关键观察点 |
|---|---|---|
| Attention Is All You Need (2017) | `attention/transformer.py`, `attention/attention.py`, `attention/decoder.py` | 缩放点积、Post-LN、正弦 PE、Xavier 初始化 |
| GPT Decoder-only + KV Cache | `attention/causal.py`, `attention/utils.py` | 因果掩码复用 `EncoderLayer`、`forward_cached` 与 `offset` 对齐 |
| RMSNorm + Pre-Norm | `attention/norm.py`, `attention/encoder.py` | `RMSNorm` 去掉均值中心化；Pre-Norm 需在输出层前补 `final_norm` |
| RoPE | `attention/embeddings.py` (`RotaryEmbedding`) | 在拼接 `past_kv` **之前**旋转新 $Q, K$，并按 `offset` 切片 |
| SwiGLU | `attention/feedforward.py` | 三线性层无偏置门控结构 |
| GQA | `attention/attention.py` (`n_kv_head`) | KV Cache 按 `n_kv_head` 存储，仅在注意力计算前 `repeat_interleave` |
| Byte-level BPE & 单卡预训练 | `attention/tokenizer.py`, `train.py` | 256 字节底座无 `<unk>`；分层 AdamW（排除 norm/bias）、Cosine LR、AMP |
| 后续演进（采样、分布式、对齐、部署） | [ROADMAP.md](../ROADMAP.md) §2.5–§4 | FlashAttention、FSDP、SFT/DPO/LoRA、vLLM 与量化 |
