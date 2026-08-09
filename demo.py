#!/usr/bin/env python3
"""
LLM from Scratch - Demo 演示脚本

这个脚本展示了如何从零实现和训练一个简单的语言模型。

运行方式:
    python3 demo.py

依赖:
    pip install torch numpy
"""

import sys
import os

# ============================================================================
# PART 1: NumPy 极简版 - 理解原理
# ============================================================================

def demo_numpy_version():
    """演示 NumPy 极简版"""
    print("=" * 60)
    print("PART 1: NumPy 极简版 - 理解原理")
    print("=" * 60)

    import numpy as np

    np.random.seed(42)

    def softmax(x, axis=-1):
        exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return exp_x / (np.sum(exp_x, axis=axis, keepdims=True) + 1e-10)

    class SimpleLM:
        def __init__(self, vocab_size, d_model=32):
            self.vocab_size = vocab_size
            self.d_model = d_model
            self.emb = np.random.randn(vocab_size, d_model) * 0.1
            self.pos_emb = np.random.randn(64, d_model) * 0.1
            self.W_q = np.random.randn(d_model, d_model) * 0.1
            self.W_k = np.random.randn(d_model, d_model) * 0.1
            self.W_v = np.random.randn(d_model, d_model) * 0.1
            self.W_o = np.random.randn(d_model, d_model) * 0.1
            self.W1 = np.random.randn(d_model, d_model * 2) * 0.1
            self.W2 = np.random.randn(d_model * 2, d_model) * 0.1
            self.gamma1 = np.ones(d_model)
            self.beta1 = np.zeros(d_model)
            self.gamma2 = np.ones(d_model)
            self.beta2 = np.zeros(d_model)
            self.W_out = np.random.randn(d_model, vocab_size) * 0.1

        def layer_norm(self, x, gamma, beta):
            mean = np.mean(x, axis=-1, keepdims=True)
            std = np.std(x, axis=-1, keepdims=True)
            return gamma * (x - mean) / (std + 1e-6) + beta

        def forward(self, x):
            seq_len = len(x)
            h = self.emb[x] + self.pos_emb[:seq_len]

            # Self-Attention
            h_ln = self.layer_norm(h, self.gamma1, self.beta1)
            Q = np.dot(h_ln, self.W_q)
            K = np.dot(h_ln, self.W_k)
            V = np.dot(h_ln, self.W_v)
            scores = np.dot(Q, K.T) / np.sqrt(self.d_model)
            attn = softmax(scores)
            h_attn = np.dot(attn, V)
            h = h + np.dot(h_attn, self.W_o)

            # FFN
            h_ln = self.layer_norm(h, self.gamma2, self.beta2)
            h_ff = np.maximum(0, np.dot(h_ln, self.W1))
            h = h + np.dot(h_ff, self.W2)

            return np.dot(h, self.W_out)

        def generate(self, start_ids, max_new=30, temperature=1.0):
            ids = list(start_ids)
            for _ in range(max_new):
                logits = self.forward(np.array(ids[-31:]))
                logits = logits[-1] / temperature
                probs = softmax(logits)
                ids.append(np.random.choice(self.vocab_size, p=probs))
            return ids

    # 训练数据
    corpus = """hello world hello world hello
this is a simple language model
learning transformers is fun and interesting
natural language processing uses deep learning
artificial intelligence is transforming the world"""

    # 分词器
    chars = sorted(set(corpus.replace('\n', ' ')))
    c2i = {c: i+1 for i, c in enumerate(chars)}
    i2c = {i+1: c for i, c in enumerate(chars)}
    c2i[' '] = 0
    i2c[0] = ' '
    vocab_size = len(chars) + 1

    def encode(s):
        return [c2i.get(c, 0) for c in s]
    def decode(ids):
        return ''.join([i2c.get(i, '') for i in ids])

    # 创建模型
    model = SimpleLM(vocab_size, d_model=32)
    print(f"词汇表大小: {vocab_size}")
    print(f"模型参数量: ~{sum(p.size for p in [model.emb, model.W_out]) + model.d_model**2 * 6:,}")

    # 训练
    all_tokens = encode(corpus.replace('\n', ' '))
    seq_len = 16
    lr = 0.1

    print("\n训练中...")
    for epoch in range(300):
        start = np.random.randint(0, len(all_tokens) - seq_len)
        input_seq = np.array(all_tokens[start:start+seq_len])
        target_seq = np.array(all_tokens[start+1:start+seq_len+1])

        logits = model.forward(input_seq)
        probs = softmax(logits, axis=-1)
        nll = -np.log(probs[np.arange(seq_len), target_seq] + 1e-10)
        loss = np.mean(nll)

        if epoch % 100 == 0:
            print(f"  Epoch {epoch}, Loss: {loss:.4f}")

        # 简化梯度更新
        grad_logits = probs.copy()
        grad_logits[np.arange(seq_len), target_seq] -= 1
        h = model.emb[input_seq] + model.pos_emb[:seq_len]
        model.W_out -= lr * np.dot(h.T, grad_logits) / seq_len

    # 生成测试
    print("\n生成测试:")
    for prompt in ["hello", "learn", "this"]:
        ids = model.generate(encode(prompt), max_new=30)
        print(f"  '{prompt}' -> '{decode(ids)}'")


# ============================================================================
# PART 2: PyTorch 版本 - 完整实现
# ============================================================================

def demo_pytorch_version():
    """演示 PyTorch 版本"""
    print("\n" + "=" * 60)
    print("PART 2: PyTorch 版本 - 完整实现")
    print("=" * 60)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import math

    class MultiHeadAttention(nn.Module):
        def __init__(self, d_model, num_heads):
            super().__init__()
            assert d_model % num_heads == 0
            self.d_model = d_model
            self.num_heads = num_heads
            self.d_k = d_model // num_heads
            self.W_q = nn.Linear(d_model, d_model)
            self.W_k = nn.Linear(d_model, d_model)
            self.W_v = nn.Linear(d_model, d_model)
            self.W_o = nn.Linear(d_model, d_model)

        def forward(self, x):
            batch, seq_len, d = x.shape
            Q = self.W_q(x).view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
            K = self.W_k(x).view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
            V = self.W_v(x).view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)

            scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
            attn = F.softmax(scores, dim=-1)
            context = torch.matmul(attn, V).transpose(1, 2).contiguous().view(batch, seq_len, d)
            return self.W_o(context)

    class SimpleTransformerLM(nn.Module):
        def __init__(self, vocab_size, d_model=64, num_heads=4, num_layers=2):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, d_model)
            self.pos_embedding = nn.Embedding(128, d_model)
            self.blocks = nn.ModuleList([
                nn.ModuleDict({
                    'attn': MultiHeadAttention(d_model, num_heads),
                    'ln1': nn.LayerNorm(d_model),
                    'ffn': nn.Sequential(nn.Linear(d_model, d_model*4), nn.ReLU(), nn.Linear(d_model*4, d_model)),
                    'ln2': nn.LayerNorm(d_model)
                }) for _ in range(num_layers)
            ])
            self.ln = nn.LayerNorm(d_model)
            self.W_out = nn.Linear(d_model, vocab_size)

        def forward(self, x):
            seq_len = x.shape[1]
            h = self.embedding(x) + self.pos_embedding(torch.arange(seq_len))
            for block in self.blocks:
                h = h + block['attn'](block['ln1'](h))
                h = h + block['ffn'](block['ln2'](h))
            return self.W_out(self.ln(h))

    # 测试
    vocab_size = 100
    model = SimpleTransformerLM(vocab_size, d_model=64, num_heads=4, num_layers=2)
    print(f"PyTorch 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    x = torch.randint(0, vocab_size, (2, 16))
    logits = model(x)
    print(f"前向传播成功, Logits shape: {logits.shape}")

    # 计算损失
    targets = torch.randint(0, vocab_size, (2, 16))
    loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
    print(f"Loss: {loss.item():.4f}")

    loss.backward()
    print("反向传播成功!")


# ============================================================================
# PART 3: minGPT 训练 - 真实数据
# ============================================================================

def demo_mingpt_training():
    """演示 minGPT 训练"""
    print("\n" + "=" * 60)
    print("PART 3: minGPT 训练 - 真实数据")
    print("=" * 60)

    # 检查 minGPT 是否可用
    try:
        sys.path.insert(0, '/Users/liyuping/minGPT')
        from mingpt.model import GPT
        from mingpt.trainer import Trainer
        from torch.utils.data import Dataset
        import torch
    except ImportError:
        print("minGPT 未安装，跳过此部分")
        print("安装方式: git clone https://github.com/karpathy/minGPT.git")
        return

    # 训练数据
    DATA = """The quick brown fox jumps over the lazy dog.
A journey of a thousand miles begins with a single step.
To be or not to be that is the question.
All that glitters is not gold.
Knowledge is power power is knowledge.
Practice makes perfect perfect practice makes perfect.
The only thing we have to fear is fear itself.
I think therefore I am.
That which does not kill us makes us stronger."""

    class CharDataset(Dataset):
        def __init__(self, data, block_size=32):
            chars = sorted(set(data))
            self.stoi = {c: i for i, c in enumerate(chars)}
            self.itos = {i: c for i, c in enumerate(chars)}
            self.vocab_size = len(chars)
            self.block_size = block_size
            self.data = data

        def __len__(self):
            return len(self.data) - self.block_size

        def __getitem__(self, idx):
            chunk = self.data[idx:idx + self.block_size + 1]
            dix = [self.stoi[s] for s in chunk]
            return torch.tensor(dix[:-1], dtype=torch.long), torch.tensor(dix[1:], dtype=torch.long)

    # 创建数据集和模型
    dataset = CharDataset(DATA, block_size=32)
    print(f"词汇表: {dataset.vocab_size} 字符")
    print(f"训练样本: {len(dataset)}")

    config = GPT.get_default_config()
    config.model_type = 'gpt-nano'
    config.vocab_size = dataset.vocab_size
    config.block_size = dataset.block_size

    model = GPT(config)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 训练
    train_config = Trainer.get_default_config()
    train_config.learning_rate = 1e-3
    train_config.max_iters = 100
    train_config.batch_size = 8
    train_config.device = 'cpu'
    train_config.num_workers = 0

    trainer = Trainer(train_config, model, dataset)

    print("\n训练中 (100 iterations)...")

    def batch_end_callback(t):
        if t.iter_num % 25 == 0:
            print(f"  iter {t.iter_num:3d} | loss {t.loss.item():.4f}")

    trainer.set_callback('on_batch_end', batch_end_callback)
    trainer.run()

    # 生成测试
    print("\n生成测试:")
    model.eval()
    with torch.no_grad():
        for prompt in ["The ", "To be", "A jo"]:
            x = torch.tensor([[dataset.stoi.get(c, 0) for c in prompt]])
            y = model.generate(x, 60, temperature=0.8, do_sample=True)[0]
            result = ''.join([dataset.itos[int(i)] for i in y])
            print(f"  [{prompt}] -> {result[len(prompt):]}")
    model.train()


# ============================================================================
# PART 4: 对比总结
# ============================================================================

def demo_summary():
    """总结对比"""
    print("\n" + "=" * 60)
    print("PART 4: 总结对比")
    print("=" * 60)

    print("""
实现对比:
┌─────────────────┬────────────┬──────────┬──────────────┐
│      版本       │   依赖     │   规模   │    用途      │
├─────────────────┼────────────┼──────────┼──────────────┤
│ NumPy 极简版    │   无       │  ~2K 参数 │ 理解原理     │
│ PyTorch 版本    │   PyTorch  │  ~90K 参数│ 掌握框架     │
│ minGPT          │   PyTorch  │  ~87K 参数│ 工业级训练   │
└─────────────────┴────────────┴──────────┴──────────────┘

学习路径:
1. simple_lm.py     -> 理解 Self-Attention 的核心思想
2. pytorch_attention.py -> 掌握 PyTorch 实现方式
3. train_mini.py    -> 学会用 minGPT 训练模型

下一步:
- 尝试更大的模型 (gpt-micro, gpt-mini)
- 使用更多训练数据 (莎士比亚、Wikipedia)
- 调整超参数 (学习率、层数、头数)
- 实现文本生成策略 (temperature, top-k, top-p)
""")


# ============================================================================
# 主函数
# ============================================================================

def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║          LLM from Scratch - Demo 演示                        ║
║                                                              ║
║  从零理解大语言模型：Transformer、Self-Attention、位置编码   ║
╚══════════════════════════════════════════════════════════════╝
    """)

    # Part 1: NumPy 极简版
    demo_numpy_version()

    # Part 2: PyTorch 版本
    demo_pytorch_version()

    # Part 3: minGPT 训练
    demo_mingpt_training()

    # Part 4: 总结
    demo_summary()

    print("\n" + "=" * 60)
    print("Demo 完成!")
    print("=" * 60)
    print("""
相关文件:
- simple_lm.py           -> NumPy 极简版
- pytorch_attention.py   -> PyTorch 完整实现
- train_mini.py          -> minGPT 训练脚本

运行方式:
  python3 demo.py              # 运行全部演示
  python3 simple_lm.py         # 单独运行 NumPy 版
  python3 pytorch_attention.py # 单独运行 PyTorch 版
  python3 train_mini.py        # 单独运行 minGPT 训练
""")


if __name__ == "__main__":
    main()
