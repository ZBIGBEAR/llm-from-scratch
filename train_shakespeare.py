"""
minGPT 训练脚本 - 使用莎士比亚数据
直接运行即可训练
"""

import torch
from torch.utils.data import Dataset
from torch.utils.data.dataloader import DataLoader
from mingpt.model import GPT
from mingpt.trainer import Trainer
import math
import os

# -----------------------------------------------------------------------------
# 莎士比亚数据 (tinyshakespeare)
# -----------------------------------------------------------------------------
SHAKESPEARE = """
First Citizen:
Up, so early, my lord, in the morning?

Second Citizen:
No word yet of the third-concerned wight.

Third Citizen:
What says King Lear? Will he leave no time?

First Citizen:
He hath ta'en from the field today.

Second Citizen:
And brings his warriours home with him.

Third Citizen:
So. The king is coming. See, his banners.

Second Citizen:
What news, my lord of York?

York:
As I am a priest,
I know not. But by my troth I think
The king is not so well as he should be.

Third Citizen:
Is that so?

First Citizen:
I tell thee, friend, there is no trusting to
The empty sound of a trump upon the march.

Second Citizen:
Then let us be gone.

Third Citizen:
Let us be gone.

First Citizen:
The king is at hand.

King:
My lords, I am come to talk of matters
Of state, and of the public good.
I have heard of your complaints, my lords,
And I will right the wrongs that you have suffered.
But first, I will know of these your grievances.
Speak, my good lord of Kent, for I have heard
You have some cause to complain of the duke
Of Albany, your brother.

Kent:
My lord, I have no cause,
No cause at all, but that I love the king
And his royal issue, and I will not see
My master's son denied his right, the which
I think my lord of Albany will give him.

King:
What say you, my lord of Cornwall?

Cornwall:
My lord, I say but what I know. The king
Doth wrong his subjects, and I will not suffer it.

King:
Cornwall, you speak too bold. Are these your words?

Cornwall:
They are, my lord.

King:
Then I must have them answered.

Cornwall:
I will not answer for any man.

King:
Then I will not hear you.

Cornwall:
Then I will not speak.

King:
Then I will not listen.

Cornwall:
Then I will not be heard.

King:
Then I will not see you.

Cornwall:
Then I will not be seen.

King:
Then I will not know you.

Cornwall:
Then I will not be known.

King:
Then I will not own you.

Cornwall:
Then I will not be owned.

King:
Then I will not hear you speak.

Cornwall:
Then I will not speak.

King:
Then I will not listen to your counsel.

Cornwall:
Then I will not give it.

King:
Then I will not be advised by you.

Cornwall:
Then I will not advise you.

King:
Then I will act without your counsel.

Cornwall:
Then I will not be responsible.

King:
Then I will not be advised.

Cornwall:
Then I will not advise.

King:
This is my answer: I will not be moved.

Cornwall:
And I am resolved to move you, my lord.

King:
How now, my lord of Kent! What think you of this?

Kent:
I think, my lord, that this is not well.

King:
Why so?

Kent:
Because, my lord, I think the king
Hath not been used to be thus answered.

King:
And why not?

Kent:
Because the king is not accustomed
To be answered so.

King:
And who told thee so?

Kent:
My own eyes, my lord.

King:
And what didst thou see?

Kent:
I saw the king, my lord.

King:
And what did the king do?

Kent:
The king did speak.

King:
And what said he?

Kent:
He said that he would not be moved.

King:
And what saidst thou to that?

Kent:
I said nothing.

King:
Why nothing?

Kent:
Because I had nothing to say.

King:
Then thou art no fit counselor for me.

Kent:
I am content to be no counselor at all.

King:
Then get thee gone.

Kent:
I am gone, my lord.

King:
And do not return.

Kent:
I will not return.

King:
Farewell.

Kent:
Farewell, my lord.
"""

# -----------------------------------------------------------------------------
# 数据集
# -----------------------------------------------------------------------------

class CharDataset(Dataset):
    def __init__(self, data, block_size=64):
        self.block_size = block_size
        chars = sorted(list(set(data)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)
        self.data = data

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        chunk = self.data[idx:idx + self.block_size + 1]
        dix = [self.stoi[s] for s in chunk]
        x = torch.tensor(dix[:-1], dtype=torch.long)
        y = torch.tensor(dix[1:], dtype=torch.long)
        return x, y

# -----------------------------------------------------------------------------
# 配置
# -----------------------------------------------------------------------------

def train():
    print("=" * 60)
    print("minGPT 莎士比亚训练")
    print("=" * 60)

    # 数据
    text = SHAKESPEARE
    train_dataset = CharDataset(text, block_size=128)

    print(f"数据长度: {len(text)} 字符")
    print(f"词汇表: {train_dataset.vocab_size} 个字符")
    print(f"训练样本: {len(train_dataset)}")

    # 模型
    model_config = GPT.get_default_config()
    model_config.model_type = 'gpt-mini'  # 小模型
    model_config.vocab_size = train_dataset.vocab_size
    model_config.block_size = train_dataset.block_size

    model = GPT(model_config)
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 训练器
    train_config = Trainer.get_default_config()
    train_config.learning_rate = 5e-4
    train_config.max_iters = 2000
    train_config.batch_size = 16
    train_config.device = 'cpu'

    trainer = Trainer(train_config, model, train_dataset)

    # 回调
    def batch_end_callback(t):
        if t.iter_num % 100 == 0:
            print(f"iter {t.iter_num:5d} | loss {t.loss.item():.4f} | "
                  f"{t.iter_dt*1000:.1f}ms/iter")

        if t.iter_num % 500 == 0 and t.iter_num > 0:
            print("\n" + "=" * 50)
            print("生成样本:")
            print("=" * 50)

            model.eval()
            with torch.no_grad():
                # 从不同开头生成
                for prompt in ["King:", "My lord,", "First Citizen:"]:
                    if prompt in text:
                        context = prompt
                        x = torch.tensor([[train_dataset.stoi.get(c, 0) for c in context]],
                                        dtype=torch.long)
                        y = model.generate(x, 200, temperature=0.8,
                                         do_sample=True, top_k=10)[0]
                        completion = ''.join([train_dataset.itos[int(i)] for i in y])
                        print(f"\n[{prompt}]")
                        print(completion[len(context):])

            model.train()

    trainer.set_callback('on_batch_end', batch_end_callback)

    print("\n开始训练...")
    print("-" * 60)

    trainer.run()

    # 最终保存
    os.makedirs("out", exist_ok=True)
    torch.save(model.state_dict(), "out/shakespeare_gpt.pt")
    print("\n模型已保存到 out/shakespeare_gpt.pt")

# -----------------------------------------------------------------------------
# 主程序
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    train()
