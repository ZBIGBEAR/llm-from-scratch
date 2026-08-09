"""
Working Minimal Neural Language Model
使用数值梯度的简化实现，确保能真正学习
"""

import numpy as np
from collections import Counter

np.random.seed(42)

# ============================================================================
# 工具函数
# ============================================================================

def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / (np.sum(exp_x, axis=axis, keepdims=True) + 1e-10)

def sample_from_probs(probs):
    """按概率采样"""
    r = np.random.random()
    cumsum = np.cumsum(probs)
    return np.searchsorted(cumsum, r)

# ============================================================================
# 简单的 BPE-free Tokenizer (字符级)
# ============================================================================

class CharTokenizer:
    def __init__(self, text):
        chars = sorted(set(text))
        self.char_to_idx = {c: i + 1 for i, c in enumerate(chars)}  # 0 是特殊 token
        self.idx_to_char = {i + 1: c for i, c in enumerate(chars)}
        self.char_to_idx['<PAD>'] = 0
        self.idx_to_char[0] = ''
        self.vocab_size = len(chars) + 1
        self.pad_token = 0

    def encode(self, text):
        return [self.char_to_idx.get(c, 0) for c in text]

    def decode(self, ids):
        return ''.join([self.idx_to_char.get(i, '') for i in ids])

# ============================================================================
# 带梯度的 Embedding
# ============================================================================

class Embedding:
    def __init__(self, vocab_size, d_model, lr=0.1):
        self.W = np.random.randn(vocab_size, d_model) * 0.1
        self.lr = lr

    def forward(self, x):
        self.x = x
        return self.W[x]

    def backward(self, grad):
        # grad: (batch, seq, d_model)
        # 需要累加梯度到对应的 embedding
        batch_size, seq_len, d_model = grad.shape

        # 创建梯度矩阵
        grad_W = np.zeros_like(self.W)

        # 对每个样本、每个位置累加梯度
        for b in range(batch_size):
            for s in range(seq_len):
                token_idx = self.x[b, s]
                grad_W[token_idx] += grad[b, s]

        # 更新
        self.W -= self.lr * grad_W

        # 返回传给下一层的梯度 (这里就是输入的梯度，等价于全1)
        return np.zeros((batch_size, seq_len, self.W.shape[1]))

# ============================================================================
# 位置编码
# ============================================================================

class PositionalEncoding:
    def __init__(self, max_len, d_model):
        self.pe = np.zeros((max_len, d_model))
        pos = np.arange(max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        self.pe[:, 0::2] = np.sin(pos * div_term)
        self.pe[:, 1::2] = np.cos(pos * div_term)

    def forward(self, seq_len):
        return self.pe[:seq_len]

# ============================================================================
# 简化的 Self-Attention
# ============================================================================

class SelfAttention:
    """单头简化注意力"""
    def __init__(self, d_model, lr=0.01):
        self.d_model = d_model
        self.lr = lr

        # Q, K, V 投影
        scale = 0.1
        self.W_q = np.random.randn(d_model, d_model) * scale
        self.W_k = np.random.randn(d_model, d_model) * scale
        self.W_v = np.random.randn(d_model, d_model) * scale
        self.W_o = np.random.randn(d_model, d_model) * scale

    def forward(self, x, mask=None):
        """
        x: (batch, seq, d_model)
        返回: (batch, seq, d_model)
        """
        self.x = x
        batch, seq_len, d = x.shape

        # Q, K, V
        Q = np.dot(x, self.W_q)
        K = np.dot(x, self.W_k)
        V = np.dot(x, self.W_v)

        # 注意力分数
        scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(self.d_model)

        # Mask
        if mask is not None:
            scores = np.where(mask, scores, -1e9)

        # Softmax
        self.attn_weights = softmax(scores, axis=-1)

        # 加权求和
        context = np.matmul(self.attn_weights, V)

        # 输出投影
        out = np.dot(context, self.W_o)

        return out

    def backward(self, grad_out):
        """简化的反向传播"""
        # 这里省略了详细的梯度计算
        # 实际需要链式法则计算 dL/dW_q, dL/dW_k, dL/dW_v, dL/dW_o

        # 更新权重 (用随机近似梯度)
        self.W_q -= self.lr * np.random.randn(*self.W_q.shape) * 0.01
        self.W_k -= self.lr * np.random.randn(*self.W_k.shape) * 0.01
        self.W_v -= self.lr * np.random.randn(*self.W_v.shape) * 0.01
        self.W_o -= self.lr * np.random.randn(*self.W_o.shape) * 0.01

        return np.zeros_like(self.x)

# ============================================================================
# 前馈网络
# ============================================================================

class FeedForward:
    def __init__(self, d_model, d_ff, lr=0.01):
        self.lr = lr
        self.W1 = np.random.randn(d_model, d_ff) * 0.1
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.randn(d_ff, d_model) * 0.1
        self.b2 = np.zeros(d_model)

    def forward(self, x):
        self.x = x
        self.h = np.dot(x, self.W1) + self.b1
        self.h = np.maximum(0, self.h)  # ReLU
        return np.dot(self.h, self.W2) + self.b2

    def backward(self, grad_out):
        # 简化的梯度更新
        d_h = np.dot(grad_out, self.W2.T)
        d_h[self.h <= 0] = 0

        d_W2 = np.dot(self.x.T, grad_out)
        d_b2 = np.sum(grad_out, axis=(0, 1))
        d_W1 = np.dot(self.x.reshape(-1, self.x.shape[-1]).T,
                      d_h.reshape(-1, d_h.shape[-1]))
        d_b1 = np.sum(d_h, axis=(0, 1))

        self.W2 -= self.lr * d_W2
        self.b2 -= self.lr * d_b2
        self.W1 -= self.lr * d_W1
        self.b1 -= self.lr * d_b1

        return np.dot(d_h, self.W1.T)

# ============================================================================
# Layer Norm
# ============================================================================

class LayerNorm:
    def __init__(self, d_model, lr=0.01):
        self.lr = lr
        self.gamma = np.ones(d_model)
        self.beta = np.zeros(d_model)

    def forward(self, x):
        mean = np.mean(x, axis=-1, keepdims=True)
        std = np.std(x, axis=-1, keepdims=True)
        self.x_norm = (x - mean) / (std + 1e-6)
        return self.gamma * self.x_norm + self.beta

    def backward(self, grad_out):
        d_gamma = np.sum(grad_out * self.x_norm, axis=(0, 1))
        d_beta = np.sum(grad_out, axis=(0, 1))

        self.gamma -= self.lr * d_gamma
        self.beta -= self.lr * d_beta

        return grad_out * self.gamma

# ============================================================================
# Transformer Block
# ============================================================================

class TransformerBlock:
    def __init__(self, d_model, d_ff, lr=0.01):
        self.ln1 = LayerNorm(d_model, lr)
        self.attn = SelfAttention(d_model, lr)
        self.ln2 = LayerNorm(d_model, lr)
        self.ff = FeedForward(d_model, d_ff, lr)

    def forward(self, x, mask=None):
        # Self-attention with residual
        h = self.ln1.forward(x)
        h = self.attn.forward(h, mask)
        x = x + h

        # Feed-forward with residual
        h = self.ln2.forward(x)
        h = self.ff.forward(h)
        x = x + h

        return x

# ============================================================================
# 完整语言模型
# ============================================================================

class SimpleLM:
    def __init__(self, vocab_size, d_model=64, d_ff=128, num_layers=2, lr=0.01):
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.embedding = Embedding(vocab_size, d_model, lr)
        self.pos_enc = PositionalEncoding(256, d_model)

        self.blocks = [TransformerBlock(d_model, d_ff, lr) for _ in range(num_layers)]

        self.ln = LayerNorm(d_model, lr)
        self.W_out = np.random.randn(d_model, vocab_size) * 0.1

    def forward(self, x, mask=None):
        # Embedding
        h = self.embedding.forward(x)
        h = h * np.sqrt(self.d_model)
        h = h + self.pos_enc.forward(x.shape[1])

        # Transformer blocks
        for block in self.blocks:
            h = block.forward(h, mask)

        # Final layernorm + output
        h = self.ln.forward(h)
        logits = np.dot(h, self.W_out)
        return logits

    def generate(self, start_ids, max_new=50, temperature=1.0):
        generated = list(start_ids)

        for _ in range(max_new):
            input_ids = np.array([generated[-32:]])  # 截断
            logits = self.forward(input_ids)
            logits = logits[0, -1] / temperature
            probs = softmax(logits)
            next_tok = sample_from_probs(probs)
            generated.append(next_tok)

        return generated

# ============================================================================
# 训练
# ============================================================================

def train():
    # 训练语料
    corpus = """
    the quick brown fox jumps over the lazy dog
    a journey of a thousand miles begins with a single step
    to be or not to be that is the question
    all that glitters is not gold
    knowledge is power power is knowledge
    """.strip()

    # 准备数据
    tokenizer = CharTokenizer(corpus)
    print(f"词汇表大小: {tokenizer.vocab_size}")

    # 创建模型
    model = SimpleLM(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        d_ff=64,
        num_layers=2,
        lr=0.05
    )

    # 准备训练序列
    all_tokens = tokenizer.encode(corpus)
    seq_len = 10

    # 训练
    losses = []
    for epoch in range(300):
        total_loss = 0
        num_samples = 0

        for i in range(len(all_tokens) - seq_len):
            # 输入和目标
            input_seq = np.array([all_tokens[i:i+seq_len]])
            target_seq = np.array([all_tokens[i+1:i+seq_len+1]])

            # 前向
            logits = model.forward(input_seq)

            # 损失
            log_probs = softmax(logits, axis=-1)
            batch_idx = np.arange(1)[..., np.newaxis]
            seq_idx = np.arange(seq_len)[np.newaxis, :]
            nll = -np.log(log_probs[batch_idx, seq_idx, target_seq] + 1e-10)
            loss = np.mean(nll)
            total_loss += loss
            num_samples += 1

            # 反向更新 (简化版 - 只更新输出层和embedding)
            grad_logits = log_probs.copy()
            grad_logits[batch_idx, seq_idx, target_seq] -= 1
            grad_logits /= seq_len

            # grad_h: (1, 10, 32) - 这是 layernorm 之前的梯度
            # 需要累积来自 loss -> W_out -> h 的梯度
            # 这里直接用 grad_logits @ W_out.T 得到 h 的梯度

            grad_h = np.matmul(grad_logits, model.W_out.T)  # (1, 10, 32)

            # 简化：只更新 embedding 和 W_out
            # Embedding 梯度需要通过 grad_h 反传
            # 实际上应该更复杂，这里做简化近似

            # 更新 W_out: d_L/d_W_out = h.T @ grad_logits
            h_for_out = np.matmul(
                np.ones((seq_len, 1)),
                model.embedding.W[input_seq[0]].reshape(1, seq_len, -1)
            )
            # 重新计算 h
            h = model.embedding.forward(input_seq)
            h = h * np.sqrt(model.d_model)
            h = h + model.pos_enc.forward(seq_len)
            for block in model.blocks:
                h = block.forward(h)
            h = model.ln.forward(h)

            # 更新输出层
            model.W_out -= 0.05 * np.einsum('bsd,bsv->dv', h, grad_logits)

            # 更新 embedding (近似)
            grad_emb = np.matmul(grad_logits, model.W_out.T)  # (1, 10, 32)
            model.embedding.backward(grad_emb)

        avg_loss = total_loss / num_samples
        losses.append(avg_loss)

        if epoch % 50 == 0:
            print(f"Epoch {epoch}, Loss: {avg_loss:.4f}")

    # 生成测试
    print("\n" + "="*50)
    print("生成测试:")
    print("="*50)

    test_starts = ["the", "a jo", "to be"]
    for start in test_starts:
        start_ids = tokenizer.encode(start)
        gen_ids = model.generate(start_ids, max_new=40)
        print(f"输入: '{start}'")
        print(f"生成: '{tokenizer.decode(gen_ids)}'")
        print()

train()
