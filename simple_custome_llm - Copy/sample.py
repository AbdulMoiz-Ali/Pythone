# sample.py
import torch
from model import TinyGPT, TinyGPTConfig
from utils import encode, decode, tokenizer
import sys
import argparse
from utils import get_vocab_size_from_tokenizer

def top_k_logits(logits, k):
    v, ix = torch.topk(logits, k)
    out = logits.clone()
    out[out < v[:, [-1]]] = -1e10
    return out

def generate(model, device, prompt, max_new_tokens=50, temperature=1.0, top_k=40):
    model.eval()
    ids = encode(prompt + " </s>")
    x = torch.tensor([ids], dtype=torch.long, device=device)
    block_size = model.block_size
    for _ in range(max_new_tokens):
        if x.size(1) > block_size:
            x_cond = x[:, -block_size:]
        else:
            x_cond = x
        logits = model(x_cond)
        logits = logits[:, -1, :] / temperature
        if top_k is not None:
            logits = top_k_logits(logits, top_k)
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        x = torch.cat((x, next_id), dim=1)
    return decode(x[0].tolist())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="I am learning")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # The vocab size must match your tokenizer
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("tokenizer.json")
    # vocab_size = tok.get_vocab_size()
    vocab_size = get_vocab_size_from_tokenizer("tokenizer.json")
    # cfg = TinyGPTConfig(vocab_size=vocab_size)
    cfg = TinyGPTConfig(
        vocab_size=vocab_size,
        n_layer=4,
        n_head=4,
        n_embd=128,
        block_size=128  # SAME AS TRAINING
    )
    model = TinyGPT(cfg)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)
    out = generate(model, device, args.prompt, max_new_tokens=40)
    print("Generated:", out)
