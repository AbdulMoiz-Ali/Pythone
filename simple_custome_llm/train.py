# train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from model import TinyGPT, TinyGPTConfig
from utils import batchify_texts
import argparse
import os
from tqdm import tqdm
from utils import get_vocab_size_from_tokenizer

class TextDataset(Dataset):
    def __init__(self, chunks):
        self.chunks = chunks
    def __len__(self): return len(self.chunks)
    def __getitem__(self, idx):
        x = torch.tensor(self.chunks[idx], dtype=torch.long)
        return x

def collate_fn(batch):
    # batch list of tensors shape (T,)
    x = torch.stack(batch)  # (B, T)
    # targets = next token (shifted)
    return x[:, :-1], x[:, 1:]

vocab_size = get_vocab_size_from_tokenizer("tokenizer.json")

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/dataset.txt")
    parser.add_argument("--vocab_size", type=int, default=5000)
    parser.add_argument("--n_layer", type=int, default=2)
    parser.add_argument("--n_head", type=int, default=2)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out_dir", default="checkpoints")
    args = parser.parse_args()

    chunks = batchify_texts(args.data, args.block_size)
    dataset = TextDataset(chunks)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate_fn(b))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # cfg = TinyGPTConfig(vocab_size=args.vocab_size, n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, block_size=args.block_size)
    cfg = TinyGPTConfig(
        vocab_size=vocab_size,
        n_layer=4,
        n_head=4,
        n_embd=128,
        block_size=128
    )
    model = TinyGPT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    os.makedirs(args.out_dir, exist_ok=True)
    global_step = 0
    for epoch in range(args.epochs):
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}")
        for xb, yb in pbar:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)  # (B, T, vocab)
            B, T, V = logits.size()
            loss = loss_fn(logits.reshape(B*T, V), yb.reshape(B*T))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            global_step += 1
            pbar.set_postfix(loss=float(loss.detach().cpu()))

        # Save checkpoint each epoch
        torch.save(model.state_dict(), os.path.join(args.out_dir, f"model_epoch{epoch+1}.pth"))
        print("Saved checkpoint", os.path.join(args.out_dir, f"model_epoch{epoch+1}.pth"))

if __name__ == "__main__":
    train()
