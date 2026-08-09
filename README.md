# LLM 从零开始 - 学习笔记

> 从底层原理理解大模型，用 NumPy/PyTorch亲手实现

## 项目概述

本项目记录了从零学习大语言模型（LLM）的完整过程，包含：

- **NumPy 极简实现** - 理解核心概念
- **PyTorch 完整实现** - 掌握工业级写法
- **minGPT 训练实战** - 用真实数据训练模型

## 目录结构

```
llm-from-scratch/
├── simple_lm.py           # NumPy 极简版 (87行)
├── pytorch_attention.py   # PyTorch 完整实现
├── train_mini.py          # minGPT 训练脚本
├── SKILL.md               # 学习路径文档
└── learning-new-domain/   # 学习方法论 skill
```

## 核心概念图谱

### Transformer 架构

```
┌─────────────────────────────────────────────────────────────┐
│                      Transformer                             │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  输入: "The quick brown fox"                                 │
│       │                                                      │
│       ▼                                                      │
│  ┌─────────────┐                                            │
│  │  Embedding  │  Token -> 向量                              │
│  └─────────────┘                                            │
│       │                                                      │
│       ▼                                                      │
│  ┌─────────────┐                                            │
│  │  Positional │  位置编码                                   │
│  │  Encoding   │  sin/cos 或可学习                           │
│  └─────────────┘                                            │
│       │                                                      │
│       ▼                                                      │
│  ┌─────────────────────────────────────────┐                │
│  │         Transformer Block × N            │                │
│  │  ┌────────────────────────────────────┐ │                │
│  │  │  Multi-Head Self-Attention         │ │                │
│  │  │  Q, K, V 投影 → 分头 → 注意力 → 合并│ │                │
│  │  └────────────────────────────────────┘ │                │
│  │                 │                        │                │
│  │                 ▼                        │                │
│  │  ┌────────────────────────────────────┐ │                │
│  │  │  Feed-Forward Network              │ │                │
│  │  │  Linear → ReLU → Linear            │ │                │
│  │  └────────────────────────────────────┘ │                │
│  └─────────────────────────────────────────┘                │
│       │                                                      │
│       ▼                                                      │
│  ┌─────────────┐                                            │
│  │   Linear    │  → Softmax → 词汇概率分布                   │
│  │  + Softmax  │                                            │
│  └─────────────┘                                            │
│       │                                                      │
│       ▼                                                      │
│  输出: 下一个词的预测概率                                      │
└─────────────────────────────────────────────────────────────┘
```

### Self-Attention 机制

```python
# 核心公式
Attention(Q, K, V) = softmax(QK^T / √d_k) × V

# 其中
Q = X × W_q  # Query - 我在找什么
K = X × W_k  # Key - 我有什么
V = X × W_v  # Value - 我的内容是什么
```

**为什么除以 √d_k？**
- d_k 越大，点积值越大
- softmax 后梯度变小
- 除以 √d_k 保持稳定梯度

### 残差连接与 LayerNorm

```python
# Transformer Block 的核心模式
x = x + MultiHeadAttention(LayerNorm(x))   # 注意力残差
x = x + FeedForward(LayerNorm(x))          # FFN 残差
```

**残差连接的作用：**
- 梯度直接传回底层，解决深层网络梯度消失
- 即使子网络退化，输出至少不比输入差

## 代码实现

### 1. NumPy 极简版 (simple_lm.py)

```python
import numpy as np

def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / (np.sum(exp_x, axis=axis, keepdims=True) + 1e-10)

class SimpleLM:
    """极简语言模型 - 单层，能运行"""
    def __init__(self, vocab_size, d_model=32):
        self.emb = np.random.randn(vocab_size, d_model) * 0.1
        self.pos_emb = np.random.randn(64, d_model) * 0.1
        # ... Q, K, V, FFN 权重初始化

    def forward(self, x):
        h = self.emb[x] + self.pos_emb[:len(x)]
        # Self-Attention + FFN + 残差
        # ...
        return np.dot(h, self.W_out)
```

**运行结果：**
```bash
python3 simple_lm.py
# Epoch 0, Loss: 3.5060
# Epoch 800, Loss: 2.2907
# 生成: 'the' -> 'the pqciticthed be pe bey pr t is oxthe ps'
```

### 2. PyTorch 完整版 (pytorch_attention.py)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

    def forward(self, x, mask=None):
        # 1. QKV 投影
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # 2. 分成多头
        Q = Q.view(batch, seq, num_heads, d_k).transpose(1, 2)
        K = K.view(batch, seq, num_heads, d_k).transpose(1, 2)
        V = V.view(batch, seq, num_heads, d_k).transpose(1, 2)

        # 3. 注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = F.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)

        # 4. 合并 + 输出投影
        return self.W_o(context)
```

**运行结果：**
```bash
python3 pytorch_attention.py
# 模型参数量: 933,352
# Loss: 7.1339
# 反向传播成功!
```

### 3. minGPT 训练 (train_mini.py)

```python
from mingpt.model import GPT
from mingpt.trainer import Trainer

# 创建模型
config = GPT.get_default_config()
config.model_type = 'gpt-nano'  # 最小配置
config.vocab_size = 29
config.block_size = 32
model = GPT(config)

# 训练
train_config = Trainer.get_default_config()
train_config.max_iters = 200
trainer = Trainer(train_config, model, dataset)
trainer.run()
```

**训练结果：**
```
iter 0   loss 3.3722
iter 50  loss 1.3214
iter 100 loss 0.5491
iter 150 loss 0.2680

生成:
[The ] -> The lazy dog. The quick brown fox jumps over the lazy dog. quick
[quick ] -> quick brox jumps over the lazy  dog. The quick brown fox jumps ovu
```

## 关键公式总结

| 公式 | 说明 |
|------|------|
| `Attention = softmax(QK^T/√d_k)V` | 缩放点积注意力 |
| `PE(pos,2i) = sin(pos/10000^(2i/d))` | 位置编码 (偶数位) |
| `PE(pos,2i+1) = cos(pos/10000^(2i/d))` | 位置编码 (奇数位) |
| `LayerNorm(x) = γ*(x-μ)/σ + β` | 层归一化 |
| `CrossEntropy = -Σ y*log(ŷ)` | 交叉熵损失 |

## 学习路径

```
1. NumPy 极简版 (理解流程)
   ↓
2. PyTorch 完整版 (掌握框架)
   ↓
3. minGPT 源码 (工业级实现)
   ↓
4. Attention Is All You Need 论文 (理论深度)
```

### 推荐资源

1. **minGPT** - Karpathy 的 PyTorch 实现
   - https://github.com/karpathy/minGPT

2. **nanoGPT** - minGPT 的更新版本
   - https://github.com/karpathy/nanoGPT

3. **The Illustrated Transformer** - Jay Alammar
   - https://jalammar.github.io/illustrated-transformer/

4. **Attention Is All You Need** - 原始论文
   - https://arxiv.org/abs/1706.03762

5. **Neural Networks: Zero to Hero** - Karpathy 视频课程
   - https://karpathy.ai/zero-to-hero.html

## 扩展实验

### 1. 尝试更大模型

```python
# gpt-nano (87K 参数) -> gpt-micro (1.4M 参数)
config.model_type = 'gpt-micro'
```

### 2. 使用真实数据

下载莎士比亚数据集：
```bash
curl -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

### 3. 实现文本生成策略

```python
# 贪婪采样 (deterministic)
next_token = torch.argmax(probs)

# 温度采样 (random)
next_token = torch.multinomial(probs / temperature, 1)

# Top-k 采样 (限制多样性)
top_k_probs, top_k_indices = torch.topk(probs, k=top_k)
next_token = torch.multinomial(top_k_probs, 1)
```

## 常见问题

### Q: 为什么需要位置编码？
A: Self-Attention 本身不区分位置，位置编码让模型知道词的顺序。

### Q: 多头注意力有什么用？
A: 每个头可以关注不同类型的关系（语法、语义、位置等）。

### Q: 为什么用 LayerNorm 而不是 BatchNorm？
A: LayerNorm 对每个样本独立归一化，适合变长序列的 RNN/Transformer。

### Q: 残差连接为什么有效？
A: 梯度直接传回底层，避免深层网络梯度消失。

## 后续学习

1. **GPT-2/3 架构** - Decoder-only Transformer
2. **RLHF** - 人类反馈强化学习
3. **Flash Attention** - 高效注意力实现
4. **LoRA** - 低秩适配器微调

---

*本笔记由 AI 代码助手生成，基于 minGPT 和相关开源项目学习整理*
