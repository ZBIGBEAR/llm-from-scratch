"""
完整 Multi-Head Attention 实现 - PyTorch 版本
对照我们的 NumPy 实现学习
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ============================================================================
# 1. Scaled Dot-Product Attention
# ============================================================================

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    缩放点积注意力

    Args:
        Q: (batch, heads, seq_q, d_k)
        K: (batch, heads, seq_k, d_k)
        V: (batch, heads, seq_v, d_v)
        mask: (batch, heads, seq_q, seq_k) 可选掩码

    Returns:
        output: (batch, heads, seq_q, d_v)
        attn_weights: (batch, heads, seq_q, seq_k)
    """
    d_k = Q.size(-1)

    # 1. 计算注意力分数
    # Q @ K^T = (batch, heads, seq_q, d_k) @ (batch, heads, d_k, seq_k)
    #          = (batch, heads, seq_q, seq_k)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # 2. 应用掩码 (如果提供)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # 3. Softmax 得到注意力权重
    attn_weights = F.softmax(scores, dim=-1)

    # 4. 加权求和
    output = torch.matmul(attn_weights, V)

    return output, attn_weights


# ============================================================================
# 2. Multi-Head Attention 模块
# ============================================================================

class MultiHeadAttention(nn.Module):
    """
    多头注意力机制

    公式: MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_o

    其中: head_i = Attention(Q*W_qi, K*W_ki, V*W_vi)
    """

    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 线性投影矩阵
        # 注意: 用 nn.Linear 而不是手动矩阵乘法，更高效且支持自动求导
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        """
        Args:
            x: (batch, seq_len, d_model) 输入张量
            mask: (batch, 1, seq_len, seq_len) 掩码

        Returns:
            output: (batch, seq_len, d_model)
            attn_weights: (batch, num_heads, seq_len, seq_len)
        """
        batch, seq_len, d_model = x.shape

        # -------------------------------------------------
        # Step 1: 线性投影得到 Q, K, V
        # -------------------------------------------------
        Q = self.W_q(x)  # (batch, seq, d_model)
        K = self.W_k(x)
        V = self.W_v(x)

        # -------------------------------------------------
        # Step 2: 分成多个头
        # Reshape: (batch, seq, d_model) -> (batch, heads, seq, d_k)
        # -------------------------------------------------
        Q = Q.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # -------------------------------------------------
        # Step 3: 计算注意力
        # -------------------------------------------------
        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

        # -------------------------------------------------
        # Step 4: 合并多头
        # (batch, heads, seq, d_k) -> (batch, seq, d_model)
        # -------------------------------------------------
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch, seq_len, d_model)

        # -------------------------------------------------
        # Step 5: 最终线性投影
        # -------------------------------------------------
        output = self.W_o(attn_output)

        return output, attn_weights


# ============================================================================
# 3. 完整 Transformer Block
# ============================================================================

class TransformerBlock(nn.Module):
    """
    Transformer 编码器块

    结构:
        x = x + MultiHeadAttn(LayerNorm(x))
        x = x + FeedForward(LayerNorm(x))
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        # Multi-Head Self-Attention
        self.attention = MultiHeadAttention(d_model, num_heads)

        # Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

        # Layer Norm (在注意力前和FFN前各一个)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        """
        Args:
            x: (batch, seq_len, d_model)
            mask: 掩码

        Returns:
            x: (batch, seq_len, d_model)
        """
        # === Self-Attention with Residual ===
        # 先 LayerNorm，再 Attention，加上残差
        attn_output, _ = self.attention(self.ln1(x), mask)
        x = x + attn_output

        # === Feed-Forward with Residual ===
        # 先 LayerNorm，再 FFN，加上残差
        x = x + self.ffn(self.ln2(x))

        return x


# ============================================================================
# 4. 完整 Transformer 语言模型
# ============================================================================

class TransformerLM(nn.Module):
    """
    Transformer 语言模型

    结构:
        Input -> Embedding + PosEnc -> [TransformerBlock x N] -> LayerNorm -> Linear -> Output
    """

    def __init__(self, vocab_size, d_model=256, num_heads=4, num_layers=4, d_ff=1024, max_seq_len=128):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model

        # Token Embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # 位置编码 (可学习)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        # 多层 Transformer Block
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ])

        # 最终 LayerNorm 和输出层
        self.ln = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, x, targets=None):
        """
        Args:
            x: (batch, seq_len) token IDs
            targets: (batch, seq_len) 可选，用于计算损失

        Returns:
            logits: (batch, seq_len, vocab_size)
            loss: 标量 (如果提供了 targets)
        """
        batch, seq_len = x.shape

        # -------------------------------------------------
        # Embedding + 位置编码
        # -------------------------------------------------
        token_emb = self.token_embedding(x)
        pos_ids = torch.arange(seq_len, device=x.device)
        pos_emb = self.position_embedding(pos_ids)
        h = token_emb + pos_emb

        # -------------------------------------------------
        # 通过 Transformer Blocks
        # -------------------------------------------------
        for block in self.blocks:
            h = block(h)

        # -------------------------------------------------
        # 输出
        # -------------------------------------------------
        h = self.ln(h)
        logits = self.output(h)

        loss = None
        if targets is not None:
            # 计算交叉熵损失
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),
                targets.view(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, start_ids, max_new=50, temperature=1.0, top_k=None):
        """
        自回归生成

        Args:
            start_ids: 起始 token 序列
            max_new: 最大生成 token 数
            temperature: 温度参数 (越高越随机)
            top_k: 只保留 top-k 概率的 token

        Returns:
            generated_ids: 生成的 token 序列
        """
        self.eval()

        generated = list(start_ids)

        for _ in range(max_new):
            # 截断到模型支持的最大长度
            input_ids = torch.tensor([generated[-64:]], dtype=torch.long)

            logits, _ = self.forward(input_ids)
            logits = logits[0, -1] / temperature

            # Top-k 过滤
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[-1]] = float('-inf')

            # 采样
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            generated.append(next_token)

        return generated


# ============================================================================
# 5. 训练示例
# ============================================================================

def train_example():
    """训练一个简单模型"""

    # 超参数
    VOCAB_SIZE = 1000
    D_MODEL = 128
    NUM_HEADS = 4
    NUM_LAYERS = 2

    # 创建模型
    model = TransformerLM(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS
    )

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 模拟输入
    batch_size = 4
    seq_len = 32
    x = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len))
    targets = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len))

    # 前向传播
    logits, loss = model(x, targets)
    print(f"输入形状: {x.shape}")
    print(f"Logits 形状: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")

    # 反向传播
    loss.backward()
    print("反向传播成功!")

    # 生成示例
    start_ids = [1, 2, 3, 4, 5]
    generated = model.generate(start_ids, max_new=20)
    print(f"生成结果: {generated}")


if __name__ == "__main__":
    train_example()
