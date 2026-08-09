# LLM From Scratch - 学习路径

## 目标
不依赖任何第三方框架（纯 NumPy），实现一个能生成句子的简化 Transformer 语言模型。

## 核心概念速览

### 1. Tokenization (分词)
- 把 "hello world" → [0, 1] 这种数字序列
- 简单实现：字符级或词级

### 2. Embedding (嵌入)
- 每个 token → 固定长度的向量
- 例如: 256 维向量表示每个词

### 3. Self-Attention (自注意力) - 核心！
```
对于每个词，计算它应该"关注"其他哪些词
output = softmax(QK^T / sqrt(d)) * V

Q = input * Wq (Query - 我在找什么)
K = input * Wk (Key - 我有什么)
V = input * Wv (Value - 我的内容是什么)
```

### 4. Feed-Forward Network
- 两层全连接网络
- 中间有 ReLU 非线性

### 5. Transformer Block
```
x = x + MultiHeadAttention(LayerNorm(x))
x = x + FeedForward(LayerNorm(x))
```

### 6. 位置编码
- 让模型知道词的位置
- 用 sin/cos 函数生成

### 7. 语言模型训练
- 输入: [0, 1, 2] (前n个词)
- 目标: [1, 2, 3] (预测下一个词)
- 损失: Cross-Entropy

### 8. 文本生成
- 从一个词开始
- 反复预测下一个词 (贪婪或采样)
