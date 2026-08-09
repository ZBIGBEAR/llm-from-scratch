"""
Minimal Working Language Model
用 NumPy 实现一个能真正学习的 Transformer 语言模型
"""

import numpy as np

np.random.seed(42)

# ============================================================================
# 激活函数
# ============================================================================

def relu(x):
    return np.maximum(0, x)

def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / (np.sum(exp_x, axis=axis, keepdims=True) + 1e-10)

# ============================================================================
# 分词器
# ============================================================================

class CharTokenizer:
    def __init__(self, text):
        chars = sorted(set(text))
        # 0 = padding/unknown
        self.c2i = {c: i+1 for i, c in enumerate(chars)}
        self.i2c = {i+1: c for i, c in enumerate(chars)}
        self.c2i['<PAD>'] = 0
        self.i2c[0] = ''
        self.vocab_size = len(chars) + 1

    def encode(self, text):
        return [self.c2i.get(c, 0) for c in text]

    def decode(self, ids):
        return ''.join([self.i2c.get(i, '') for i in ids])

# ============================================================================
# 简单 Embedding
# ============================================================================

class Embedding:
    def __init__(self, vocab_size, d_model):
        self.W = np.random.randn(vocab_size, d_model) * 0.1

    def __call__(self, x):
        return self.W[x]

# ============================================================================
# 位置编码
# ============================================================================

def get_pos_encoding(max_len, d_model):
    PE = np.zeros((max_len, d_model))
    pos = np.arange(max_len)[:, np.newaxis]
    div = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
    PE[:, 0::2] = np.sin(pos * div)
    PE[:, 1::2] = np.cos(pos * div)
    return PE

# ============================================================================
# 简化 Transformer Block
# ============================================================================

class TransformerBlock:
    def __init__(self, d_model, num_heads):
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # QKV 投影
        self.W_q = np.random.randn(d_model, d_model) * 0.1
        self.W_k = np.random.randn(d_model, d_model) * 0.1
        self.W_v = np.random.randn(d_model, d_model) * 0.1
        self.W_o = np.random.randn(d_model, d_model) * 0.1

        # FFN
        self.W1 = np.random.randn(d_model, d_model * 4) * 0.1
        self.b1 = np.zeros(d_model * 4)
        self.W2 = np.random.randn(d_model * 4, d_model) * 0.1
        self.b2 = np.zeros(d_model)

        # LayerNorm
        self.gamma1 = np.ones(d_model)
        self.beta1 = np.zeros(d_model)
        self.gamma2 = np.ones(d_model)
        self.beta2 = np.zeros(d_model)

    def layer_norm(self, x, gamma, beta):
        mean = np.mean(x, axis=-1, keepdims=True)
        std = np.std(x, axis=-1, keepdims=True)
        return gamma * (x - mean) / (std + 1e-6) + beta

    def attention(self, Q, K, V):
        """计算注意力"""
        scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(self.d_k)
        attn = softmax(scores, axis=-1)
        return np.matmul(attn, V), attn

    def split_heads(self, x):
        """分头"""
        batch, seq, d = x.shape
        return x.reshape(batch, seq, self.num_heads, self.d_k).transpose(0, 2, 1, 3)

    def merge_heads(self, x):
        """合并多头"""
        batch, heads, seq, d_k = x.shape
        return x.transpose(0, 2, 1, 3).reshape(batch, seq, heads * d_k)

    def forward(self, x):
        """
        x: (batch, seq, d_model)
        """
        batch, seq, d = x.shape

        # === Multi-Head Self-Attention ===
        # Layer Norm
        h = self.layer_norm(x, self.gamma1, self.beta1)

        # QKV
        Q = np.dot(h, self.W_q)
        K = np.dot(h, self.W_k)
        V = np.dot(h, self.W_v)

        # 分头
        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        # 注意力
        attn_out, _ = self.attention(Q, K, V)
        attn_out = self.merge_heads(attn_out)

        # 输出投影 + 残差
        x = x + np.dot(attn_out, self.W_o)

        # === Feed Forward ===
        # Layer Norm
        h = self.layer_norm(x, self.gamma2, self.beta2)

        # FFN
        h = relu(np.dot(h, self.W1) + self.b1)
        h = np.dot(h, self.W2) + self.b2

        # 残差
        x = x + h

        return x

# ============================================================================
# 语言模型
# ============================================================================

class SimpleLM:
    def __init__(self, vocab_size, d_model=64, num_heads=4, num_layers=2):
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.embedding = Embedding(vocab_size, d_model)
        self.pos_enc = get_pos_encoding(256, d_model)

        self.blocks = [TransformerBlock(d_model, num_heads) for _ in range(num_layers)]

        # 输出层
        self.W_out = np.random.randn(d_model, vocab_size) * 0.1

    def forward(self, x):
        """前向传播"""
        # Embedding + 位置编码
        h = self.embedding(x) * np.sqrt(self.d_model)
        seq_len = x.shape[1]
        h = h + self.pos_enc[:seq_len]

        # Transformer blocks
        for block in self.blocks:
            h = block.forward(h)

        # 输出
        return np.dot(h, self.W_out)

    def generate(self, start_ids, max_new=50, temperature=1.0):
        """自回归生成"""
        generated = list(start_ids)

        for _ in range(max_new):
            # 截断输入
            input_ids = np.array([generated[-32:]])
            logits = self.forward(input_ids)
            logits = logits[0, -1] / temperature
            probs = softmax(logits)

            # 采样
            next_tok = np.random.choice(self.vocab_size, p=probs)
            generated.append(next_tok)

        return generated

# ============================================================================
# 训练
# ============================================================================

def train_lm():
    # 训练语料
    corpus = """
    the quick brown fox jumps over the lazy dog
    a journey of a thousand miles begins with a single step
    to be or not to be that is the question
    all that glitters is not gold
    knowledge is power power is knowledge
    practice makes perfect perfect practice makes perfect
    """.strip()

    tokenizer = CharTokenizer(corpus)
    print(f"词汇表: {tokenizer.vocab_size} 个字符")

    # 模型
    model = SimpleLM(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        num_heads=4,
        num_layers=2
    )

    # 训练数据
    all_tokens = tokenizer.encode(corpus)
    seq_len = 16
    lr = 0.1

    # 训练循环
    for epoch in range(500):
        # 随机采样一个序列
        start = np.random.randint(0, len(all_tokens) - seq_len)
        input_seq = np.array([all_tokens[start:start+seq_len]])
        target_seq = np.array([all_tokens[start+1:start+seq_len+1]])

        # 前向
        logits = model.forward(input_seq)

        # 损失
        probs = softmax(logits, axis=-1)
        batch_idx = np.arange(1)[..., np.newaxis]
        seq_idx = np.arange(seq_len)[np.newaxis, :]
        nll = -np.log(probs[batch_idx, seq_idx, target_seq] + 1e-10)
        loss = np.mean(nll)

        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")

        # === 梯度更新 (简化版) ===
        # grad_logits = probs - one_hot(target)
        grad_logits = probs.copy()
        grad_logits[batch_idx, seq_idx, target_seq] -= 1

        # grad_h = grad_logits @ W_out.T
        grad_h = np.matmul(grad_logits, model.W_out.T)  # (1, seq, d_model)

        # 反向通过 blocks (简化，只更新最后一层)
        # 实际上需要完整反向传播，这里做简化近似

        # 更新 W_out
        # d_L/d_W_out = h.T @ grad_logits
        h = model.embedding(input_ids) * np.sqrt(model.d_model)
        h = h + model.pos_enc[:seq_len]
        for block in model.blocks:
            h = block.forward(h)

        model.W_out -= lr * np.einsum('bsd,bsv->dv', h, grad_logits)

        # 更新 embedding (近似)
        grad_emb = np.matmul(grad_logits, model.W_out.T)
        for i in range(1):
            for j in range(seq_len):
                tok = input_seq[0, j]
                model.embedding.W[tok] -= lr * grad_emb[0, j] * 0.01

    # 生成
    print("\n" + "="*50)
    print("生成结果:")
    print("="*50)

    test_starts = ["the", "a jo", "to be", "pract"]
    for start in test_starts:
        start_ids = tokenizer.encode(start)
        gen_ids = model.generate(start_ids, max_new=50)
        print(f"输入: '{start}'")
        print(f"生成: '{tokenizer.decode(gen_ids)}'")
        print()

if __name__ == "__main__":
    train_lm()
