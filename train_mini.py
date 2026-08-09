"""
minGPT 快速训练脚本
"""
import torch
from torch.utils.data import Dataset
import sys
sys.path.insert(0, '/Users/liyuping/minGPT')
from mingpt.model import GPT
from mingpt.trainer import Trainer

# 简单训练数据
DATA = 'ab ' * 100 + 'abc ' * 100 + 'abcd ' * 100 + 'abcde ' * 100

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


def main():
    print("=" * 50)
    print("minGPT 快速训练")
    print("=" * 50)

    # 数据
    dataset = CharDataset(DATA, block_size=32)
    print(f"词汇表: {dataset.vocab_size} 字符")
    print(f"训练样本: {len(dataset)}")

    # 模型
    config = GPT.get_default_config()
    config.model_type = 'gpt-nano'
    config.vocab_size = dataset.vocab_size
    config.block_size = dataset.block_size

    model = GPT(config)
    params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {params:,}")

    # 训练器
    train_config = Trainer.get_default_config()
    train_config.learning_rate = 1e-3
    train_config.max_iters = 150
    train_config.batch_size = 8
    train_config.device = 'cpu'
    train_config.num_workers = 0  # 避免多进程问题

    trainer = Trainer(train_config, model, dataset)

    # 回调
    def batch_end_callback(t):
        if t.iter_num % 30 == 0:
            print(f"iter {t.iter_num:4d} | loss {t.loss.item():.4f}")

        if t.iter_num % 75 == 0 and t.iter_num > 0:
            print("\n--- 生成样本 ---")
            model.eval()
            with torch.no_grad():
                for prompt in ["ab ", "abc ", "a"]:
                    x = torch.tensor([[dataset.stoi.get(c, 0) for c in prompt]],
                                    dtype=torch.long)
                    y = model.generate(x, 50, temperature=0.8, do_sample=True)[0]
                    result = ''.join([dataset.itos[i] for i in y])
                    print(f"[{prompt}] -> {result[len(prompt):]}")
            model.train()

    trainer.set_callback('on_batch_end', batch_end_callback)

    print("\n开始训练...")
    trainer.run()
    print("\n训练完成!")


if __name__ == "__main__":
    main()
