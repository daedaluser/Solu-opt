import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from torch.nn.functional import pad as torch_pad
from torch.utils.data import random_split
from torch.utils.data import DataLoader
import esm


# ---------- 1. 手动读 ESM-2 vocab.txt ----------
vocab_file = "/home/liaoge/solu-pro/esm2_t33_650M_UR50D/vocab.txt"
with open(vocab_file, encoding="utf-8") as f:
    tokens = [line.rstrip() for line in f]

# 构建与 fair-esm 一致的字典 & 特殊符 id
ESM_VOCAB = {tok: idx for idx, tok in enumerate(tokens)}
pad_idx  = ESM_VOCAB['<pad>']
mask_idx = ESM_VOCAB['<mask>']
cls_idx  = ESM_VOCAB['<cls>']
eos_idx  = ESM_VOCAB['<eos>']
AA_VOCAB_SIZE = len(tokens)      # 33

# ---------- 你的现成字典 ----------
ALPHABET_SS = "GHIBEST-"           # 0-7
SPECIAL_SS = {"eos": 8, "pad": 9, "mask": 10, "unknown": 11, "cls": 12}
SS_VOCAB   = {c: i for i, c in enumerate(ALPHABET_SS)}
SS_VOCAB.update(SPECIAL_SS)        # 现在 0-12 共 13 类

# ---------- 二级结构 tokenize ----------
def tokenize_ss(sec: str, max_len: int = 300) -> list[int]:
    """按你的 8 类字典映射，长度截断"""
    return [SS_VOCAB.get(aa, SS_VOCAB['unknown']) for aa in sec[:max_len]]

def tokenize_esm(seq: str, max_len: int = 300):
    return [ESM_VOCAB.get(aa, ESM_VOCAB['<unk>']) for aa in seq[:max_len]]


# ---------- 3. Dataset ----------
class SoluDataset(Dataset):
    def __init__(self,
                 csv_path: str = "/home/liaoge/solu-pro/train.csv",
                 max_len: int = 300):
        df = pd.read_csv(csv_path)
        # 1. 过滤长度
        df = df[df['Seq_Len'] <= max_len].reset_index(drop=True)
        self.max_len = max_len
        self.records = df[['Sequence', 'Secstructure', 'predicted_probability']].values.tolist()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):

        seq_raw, sec_raw, solu = self.records[idx]
        seq_id = tokenize_esm(seq_raw, self.max_len)
        sec_id = tokenize_ss(sec_raw, self.max_len)
        return {
            'seq': torch.tensor(seq_id, dtype=torch.long),
            'sec': torch.tensor(sec_id, dtype=torch.long),
            'solu': torch.tensor(float(solu), dtype=torch.float),
            'len': torch.tensor(len(seq_id), dtype=torch.long)
        }

# ---------- 4. collate_fn ----------
def collate_fn(batch):
    """动态 pad 到 batch 内最长"""
    seq = torch.nn.utils.rnn.pad_sequence(
        [b['seq'] for b in batch], batch_first=True, padding_value=pad_idx)
    sec = torch.nn.utils.rnn.pad_sequence(
        [b['sec'] for b in batch], batch_first=True, padding_value=SS_VOCAB["pad"])
    solu = torch.stack([b['solu'] for b in batch])
    lens = torch.stack([b['len'] for b in batch])
    return {'seq': seq, 'sec': sec, 'solu': solu, 'len': lens}

# ---------- 5. 使用示例 ----------
if __name__ == '__main__':
    dataset = SoluDataset(max_len=300)
    loader = DataLoader(dataset, batch_size=32, shuffle=True,
                        collate_fn=collate_fn, num_workers=4)
    for batch in loader:
        print(batch['seq'].shape, batch['sec'].shape, batch['solu'].shape)
        break


    
# if __name__ == "__main__":
#     import os
#     csv_path = "/home/liaoge/solu-pro/solu_regression/PDB_sec_le600_stdAA_withPred_clean.csv"
#     assert os.path.exists(csv_path), "把 csv 放到当前目录！"

#     # 1. 实例化
#     ds = SoluDataset(csv_path, max_len=600)   # 先用短长度跑通

#     # 2. 随机抽 3 条
#     for i in [0, 1000]:
#         input_ids, labels = ds[i]
#         print(f"sample {i}:")
#         print("  input_ids shape:", input_ids.shape)      # 应 [L]
#         print("  labels  shape:", labels.shape)          # 应 [L]
#         print("  input_ids[:10]:", input_ids[:10])
#         print("  prob", labels)
#         print("  input_ids len:", input_ids.shape)
#         print("  labels len:", labels.shape)
#         print("-" * 50)

#     # 3. DataLoader 跑 1 个 batch

#     loader = DataLoader(ds, batch_size=128, shuffle=True,
#                         collate_fn=lambda b: tuple(zip(*b)))  # 简单拼接
#     batch = next(iter(loader))
#     input_ids_batch, labels_batch = batch
#     print("Batch 长度分布:", [len(x) for x in input_ids_batch])
#     print("Batch 长度分布:", [x for x in labels_batch])
#     # print("Batch 标签范围:", torch.cat([y for y in labels_batch]).min(),
#     #                         torch.cat([y for y in labels_batch]).max())
#     full_ds = SoluDataset(csv_path, max_len=600)

#     train_len = int(0.95 * len(full_ds))   # 可按需改
#     val_len   = len(full_ds) - train_len
#     train_ds, val_ds = random_split(
#         full_ds, 
#         [train_len, val_len],
#         generator=torch.Generator().manual_seed(42)  # 固定种子，可复现
#     )

#     train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=8)
#     val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=8)
#     batch = next(iter(train_loader))
#     input_ids_batch, labels_batch = batch
#     print("Batch 长度分布:", [len(x) for x in input_ids_batch])
#     print("Batch 长度尺寸:", input_ids_batch.shape)
#     print("Batch 长度分布:", [x for x in labels_batch])
#     print("Batch 长度尺寸:", labels_batch.shape)
#     # print("Batch 标签范围:", torch.cat([y for y in labels_batch]).min(),
#     #                         torch.cat([y for y in labels_batch]).max())
