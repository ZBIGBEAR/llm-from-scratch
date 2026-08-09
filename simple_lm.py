"""
Simplest Working Language Model
最简可工作的 Transformer 语言模型 - 纯 NumPy
"""

import numpy as np

np.random.seed(42)

def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / (np.sum(exp_x, axis=axis, keepdims=True) + 1e-10)

def layer_norm(x, gamma, beta, eps=1e-6):
    mean = np.mean(x, axis=-1, keepdims=True)
    std = np.std(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / (std + eps) + beta

class SimpleLM:
    """极简语言模型 - 单头注意力，无残差"""

    def __init__(self, vocab_size, d_model=32):
        self.vocab_size = vocab_size
        self.d_model = d_model

        # Embedding
        self.emb = np.random.randn(vocab_size, d_model) * 0.1

        # 位置编码 (简单可学习)
        self.pos_emb = np.random.randn(64, d_model) * 0.1

        # Q, K, V 投影
        self.W_q = np.random.randn(d_model, d_model) * 0.1
        self.W_k = np.random.randn(d_model, d_model) * 0.1
        self.W_v = np.random.randn(d_model, d_model) * 0.1
        self.W_o = np.random.randn(d_model, d_model) * 0.1

        # FFN
        self.W1 = np.random.randn(d_model, d_model * 2) * 0.1
        self.b1 = np.zeros(d_model * 2)
        self.W2 = np.random.randn(d_model * 2, d_model) * 0.1
        self.b2 = np.zeros(d_model)

        # LayerNorm 参数
        self.gamma1 = np.ones(d_model)
        self.beta1 = np.zeros(d_model)
        self.gamma2 = np.ones(d_model)
        self.beta2 = np.zeros(d_model)

        # 输出层
        self.W_out = np.random.randn(d_model, vocab_size) * 0.1

    def forward(self, x):
        """x: (seq_len,)"""
        seq_len = len(x)

        # Embedding + 位置编码
        h = self.emb[x] + self.pos_emb[:seq_len]  # (seq, d_model)

        # === Self-Attention ===
        h_ln = layer_norm(h, self.gamma1, self.beta1)

        Q = np.dot(h_ln, self.W_q)
        K = np.dot(h_ln, self.W_k)
        V = np.dot(h_ln, self.W_v)

        # 注意力分数
        scores = np.dot(Q, K.T) / np.sqrt(self.d_model)  # (seq, seq)
        attn = softmax(scores, axis=-1)
        h_attn = np.dot(attn, V)  # (seq, d_model)
        h = h + np.dot(h_attn, self.W_o)  # 残差

        # === Feed Forward ===
        h_ln = layer_norm(h, self.gamma2, self.beta2)
        h_ff = np.maximum(0, np.dot(h_ln, self.W1) + self.b1)  # ReLU
        h = h + np.dot(h_ff, self.W2)  # 残差

        # 输出
        logits = np.dot(h, self.W_out)  # (seq, vocab)
        return logits

    def generate(self, start_ids, max_new=50, temperature=1.0):
        """生成文本"""
        ids = list(start_ids)
        for _ in range(max_new):
            input_ids = ids[-31:] if len(ids) > 31 else ids
            logits = self.forward(np.array(input_ids))
            logits = logits[-1] / temperature
            probs = softmax(logits)
            next_id = np.random.choice(self.vocab_size, p=probs)
            ids.append(next_id)
        return ids

def train():
    # 语料
    corpus = """the quick brown fox jumps over the lazy dog
    a journey of a thousand miles begins with a single step
    to be or not to be that is the question
    all that glitters is not gold
    knowledge is power power is knowledge
    practice makes perfect perfect practice makes perfect"""

    # 分词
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

    print(f"词汇表: {vocab_size} 个")

    # 模型
    model = SimpleLM(vocab_size, d_model=64)

    # 训练
    all_tokens = encode(corpus.replace('\n', ' '))
    seq_len = 16
    lr = 0.1

    for epoch in range(1000):
        # 随机采样
        start = np.random.randint(0, len(all_tokens) - seq_len)
        input_seq = np.array(all_tokens[start:start+seq_len])
        target_seq = np.array(all_tokens[start+1:start+seq_len+1])

        # 前向
        logits = model.forward(input_seq)  # (seq, vocab)

        # 损失
        probs = softmax(logits, axis=-1)
        nll = -np.log(probs[np.arange(seq_len), target_seq] + 1e-10)
        loss = np.mean(nll)

        if epoch % 200 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")

        # === 简化梯度更新 ===
        grad_logits = probs.copy()
        grad_logits[np.arange(seq_len), target_seq] -= 1

        # 输出层
        h = model.emb[input_seq] + model.pos_emb[:seq_len]
        model.W_out -= lr * np.dot(h.T, grad_logits) / seq_len

        # 更新 embedding
        grad_h = np.dot(grad_logits, model.W_out.T)
        for i in range(seq_len):
            model.emb[input_seq[i]] -= lr * grad_h[i] * 0.1

    # 生成
    print("\n" + "="*50)
    print("生成结果:")
    print("="*50)

    tests = ["the", "a jo", "to be", "pract", "know"]
    for t in tests:
        ids = model.generate(encode(t), max_new=40)
        print(f"'{t}' -> '{decode(ids)}'")

if __name__ == "__main__":
    train()
