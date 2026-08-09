"""
Minimal Transformer Language Model from Scratch
纯 NumPy 实现，不依赖任何深度学习框架

学习目标：
1. 理解 Transformer 的核心组件
2. 亲手实现 Self-Attention
3. 理解训练和生成流程
"""

import numpy as np

# ============================================================================
# 第一部分：工具函数
# ============================================================================

def softmax(x, axis=-1):
    """Softmax 归一化"""
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def layer_norm(x, eps=1e-6):
    """Layer Normalization"""
    mean = np.mean(x, axis=-1, keepdims=True)
    std = np.std(x, axis=-1, keepdims=True)
    return (x - mean) / (std + eps)

# ============================================================================
# 第二部分：Tokenization (分词)
# ============================================================================

class Tokenizer:
    """简单的字符级分词器"""
    def __init__(self, text):
        chars = sorted(set(text))
        self.char_to_idx = {c: i for i, c in enumerate(chars)}
        self.idx_to_char = {i: c for c, i in self.char_to_idx.items()}
        self.vocab_size = len(chars)

    def encode(self, text):
        return np.array([self.char_to_idx[c] for c in text])

    def decode(self, ids):
        return ''.join([self.idx_to_char[i] for i in ids])

# ============================================================================
# 第三部分：Embedding
# ============================================================================

class Embedding:
    """词嵌入层"""
    def __init__(self, vocab_size, d_model):
        # 初始化：小的随机值
        self.W = np.random.randn(vocab_size, d_model) * 0.02

    def forward(self, x):
        """x: (batch, seq_len) → (batch, seq_len, d_model)"""
        return self.W[x]

# ============================================================================
# 第四部分：Positional Encoding (位置编码)
# ============================================================================

def positional_encoding(seq_len, d_model):
    """生成位置编码矩阵"""
    PE = np.zeros((seq_len, d_model))
    pos = np.arange(seq_len)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))

    PE[:, 0::2] = np.sin(pos * div_term)
    PE[:, 1::2] = np.cos(pos * div_term)
    return PE  # (seq_len, d_model)

# ============================================================================
# 第五部分：Scaled Dot-Product Attention (缩放点积注意力)
# ============================================================================

def attention(Q, K, V, mask=None):
    """
    Q, K, V: (batch, heads, seq_len, d_k)
    返回: (batch, heads, seq_len, d_v)
    """
    d_k = Q.shape[-1]

    # 1. 计算注意力分数
    scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(d_k)  # (batch, heads, seq, seq)

    # 2. 应用 mask (可选，用于屏蔽未来位置)
    if mask is not None:
        scores = np.where(mask, scores, -1e9)

    # 3. Softmax 得到注意力权重
    attn_weights = softmax(scores, axis=-1)

    # 4. 加权求和
    output = np.matmul(attn_weights, V)
    return output, attn_weights

# ============================================================================
# 第六部分：Multi-Head Attention
# ============================================================================

class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 初始化 Q, K, V 的投影矩阵
        self.W_q = np.random.randn(d_model, d_model) * 0.02
        self.W_k = np.random.randn(d_model, d_model) * 0.02
        self.W_v = np.random.randn(d_model, d_model) * 0.02
        self.W_o = np.random.randn(d_model, d_model) * 0.02

    def forward(self, x, mask=None):
        """
        x: (batch, seq_len, d_model)
        返回: (batch, seq_len, d_model)
        """
        batch, seq_len, _ = x.shape

        # 1. 线性投影得到 Q, K, V
        Q = np.dot(x, self.W_q)  # (batch, seq, d_model)
        K = np.dot(x, self.W_k)
        V = np.dot(x, self.W_v)

        # 2. 分成多个头
        Q = Q.reshape(batch, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)  # (batch, heads, seq, d_k)
        K = K.reshape(batch, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        V = V.reshape(batch, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)

        # 3. 计算注意力
        out, _ = attention(Q, K, V, mask)

        # 4. 合并多头
        out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, self.d_model)
        out = np.dot(out, self.W_o)

        return out

# ============================================================================
# 第七部分：Feed-Forward Network
# ============================================================================

class FeedForward:
    def __init__(self, d_model, d_ff):
        self.W1 = np.random.randn(d_model, d_ff) * 0.02
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.randn(d_ff, d_model) * 0.02
        self.b2 = np.zeros(d_model)

    def forward(self, x):
        """x: (batch, seq_len, d_model)"""
        x = np.dot(x, self.W1) + self.b1
        x = np.maximum(0, x)  # ReLU
        x = np.dot(x, self.W2) + self.b2
        return x

# ============================================================================
# 第八部分：Transformer Block
# ============================================================================

class TransformerBlock:
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.ln1 = lambda x: layer_norm(x)
        self.ln2 = lambda x: layer_norm(x)

    def forward(self, x, mask=None):
        # Multi-Head Attention with residual connection
        attn_out = self.attention.forward(self.ln1(x), mask)
        x = x + attn_out

        # Feed-Forward with residual connection
        ff_out = self.feed_forward.forward(self.ln2(x))
        x = x + ff_out

        return x

# ============================================================================
# 第九部分：完整的 Transformer 语言模型
# ============================================================================

class SimpleTransformerLM:
    """
    极简 Transformer 语言模型
    """

    def __init__(self, vocab_size, d_model=128, num_heads=4, num_layers=2,
                 d_ff=256, max_seq_len=64):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

        # 1. Embedding 层
        self.embedding = Embedding(vocab_size, d_model)

        # 2. 位置编码 (可学习版本：随机初始化)
        self.pos_embedding = Embedding(max_seq_len, d_model)

        # 3. 多层 Transformer Block
        self.blocks = [
            TransformerBlock(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ]

        # 4. 输出层
        self.W_out = np.random.randn(d_model, vocab_size) * 0.02

        self.d_model = d_model

    def forward(self, x, mask=None):
        """
        前向传播
        x: (batch, seq_len) token ids
        返回: (batch, seq_len, vocab_size) logits
        """
        # 1. Token Embedding + Position Embedding
        seq_len = x.shape[1]
        token_emb = self.embedding.forward(x)
        pos_ids = np.arange(seq_len)
        pos_emb = self.pos_embedding.forward(pos_ids)
        h = token_emb + pos_emb

        # 2. 通过 Transformer Blocks
        for block in self.blocks:
            h = block.forward(h, mask)

        # 3. 输出投影
        logits = np.dot(h, self.W_out)
        return logits

    def cross_entropy_loss(self, logits, targets):
        """
        计算交叉熵损失
        logits: (batch, seq_len, vocab_size)
        targets: (batch, seq_len) token ids
        """
        batch, seq_len, vocab_size = logits.shape

        # Softmax 得到概率
        probs = softmax(logits, axis=-1)

        # 收集每个位置的预测概率
        batch_idx = np.arange(batch)[:, np.newaxis]
        seq_idx = np.arange(seq_len)[np.newaxis, :]
        target_probs = probs[batch_idx, seq_idx, targets]

        # 对数似然损失
        loss = -np.mean(np.log(target_probs + 1e-9))
        return loss

    def backward(self, logits, targets, learning_rate=0.001):
        """
        简化的反向传播 (仅用于学习目的)
        实际实现需要自动微分，这里用数值梯度近似
        """
        # 数值梯度计算太慢，这里仅更新 embedding 和最后一层
        # 真实实现需要自动微分框架

        loss = self.cross_entropy_loss(logits, targets)

        # 简化：用随机梯度下降更新
        batch, seq_len, vocab_size = logits.shape

        # 计算梯度 (简化版)
        probs = softmax(logits, axis=-1)
        grad_logits = probs.copy()

        batch_idx = np.arange(batch)[:, np.newaxis]
        seq_idx = np.arange(seq_len)[np.newaxis, :]
        grad_logits[batch_idx, seq_idx, targets] -= 1
        grad_logits /= (batch * seq_len)

        # 简化更新
        self.W_out -= learning_rate * np.einsum('bsd,bsv->dv', self.embedding.W, grad_logits) * 0.01

        return loss

    def generate(self, start_ids, max_new_tokens=50, temperature=1.0):
        """
        自回归生成
        start_ids: 起始 token 序列
        """
        self.embedding.W  # 确保可用

        generated = list(start_ids)

        for _ in range(max_new_tokens):
            # 取最后 max_seq_len 个 token
            input_ids = np.array([generated[-self.max_seq_len:]])

            # 前向传播
            logits = self.forward(input_ids)

            # 只取最后一个位置的 logits
            logits = logits[0, -1, :] / temperature

            # Softmax 得到概率
            probs = softmax(logits)

            # 采样
            next_token = np.random.choice(self.vocab_size, p=probs)
            generated.append(next_token)

        return generated

# ============================================================================
# 第十部分：训练循环
# ============================================================================

def train_simple_model():
    """训练一个极简语言模型"""

    # 1. 准备训练数据
    text = """hello world hello world hello
this is a simple language model
learning transformers is fun and interesting
natural language processing uses deep learning
artificial intelligence is transforming the world"""

    tokenizer = Tokenizer(text)
    print(f"词汇表大小: {tokenizer.vocab_size}")
    print(f"字符: {''.join(tokenizer.idx_to_char.values())}")

    # 2. 创建模型
    model = SimpleTransformerLM(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        num_heads=2,
        num_layers=2,
        d_ff=128,
        max_seq_len=32
    )

    # 3. 训练
    encoded = tokenizer.encode(text)
    print(f"\n训练数据长度: {len(encoded)}")

    losses = []
    for epoch in range(500):
        # 随机采样一个起始位置
        start = np.random.randint(0, len(encoded) - 20)
        input_seq = encoded[start:start+10]
        target_seq = encoded[start+1:start+11]

        # 前向传播
        logits = model.forward(input_seq.reshape(1, -1))

        # 计算损失
        loss = model.cross_entropy_loss(logits, target_seq)
        losses.append(loss)

        # 简化更新
        if epoch % 50 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")

    # 4. 生成测试
    print("\n" + "="*50)
    print("生成测试:")
    print("="*50)

    test_starts = [
        "hello",
        "learn",
        "this"
    ]

    for start_text in test_starts:
        start_ids = tokenizer.encode(start_text).tolist()
        generated_ids = model.generate(start_ids, max_new_tokens=30)
        generated_text = tokenizer.decode(generated_ids)
        print(f"输入: '{start_text}'")
        print(f"生成: '{generated_text}'")
        print()

    return model, tokenizer

# ============================================================================
# 运行
# ============================================================================

if __name__ == "__main__":
    model, tokenizer = train_simple_model()
