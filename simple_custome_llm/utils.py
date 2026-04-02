# utils.py
import torch
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("tokenizer.json")

def encode(text):
    # returns list of token ids
    return tokenizer.encode(text).ids

def decode(ids):
    return tokenizer.decode(ids)

def get_vocab_size_from_tokenizer(path="tokenizer.json"):
    tok = Tokenizer.from_file(path)
    return tok.get_vocab_size()

def batchify_texts(file_path, block_size):
    # read lines, encode, concatenate, create chunks of block_size
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    all_ids = []
    for l in lines:
        ids = encode(l + " </s>")  # sentence end token
        all_ids.extend(ids)
    # create blocks
    chunks = []
    for i in range(0, max(0, len(all_ids) - block_size), block_size):
        chunk = all_ids[i:i+block_size]
        if len(chunk) == block_size:
            chunks.append(chunk)
    return chunks
