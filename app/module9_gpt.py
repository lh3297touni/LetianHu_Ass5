import os
import re
from collections import Counter

import requests
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# load

def load_and_tokenize():
    url = "https://www.gutenberg.org/cache/epub/1184/pg1184.txt"
    text = requests.get(url).text

    # 截取正文部分
    start_idx = text.find("Chapter 1.")
    end_idx = text.rfind("Chapter 5.")  # 和 notebook 一样
    text = text[start_idx:end_idx]

    # 简单清洗
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text)
    tokens = text.split()
    return tokens


def build_vocab_and_encode(tokens, vocab_size=10000):
    counter = Counter(tokens)

    vocab = {word: idx + 2 for idx, (word, _) in enumerate(counter.most_common(vocab_size - 2))}
    vocab["<PAD>"] = 0
    vocab["<UNK>"] = 1
    inv_vocab = {idx: word for word, idx in vocab.items()}

    encoded = [vocab.get(word, vocab["<UNK>"]) for word in tokens]
    return vocab, inv_vocab, encoded


SEQ_LEN = 30


class TextDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data) - SEQ_LEN

    def __getitem__(self, idx):
        return (
            torch.tensor(self.data[idx:idx + SEQ_LEN]),
            torch.tensor(self.data[idx + 1:idx + SEQ_LEN + 1]),
        )


# model

def causal_attention_mask(n_dest, n_src, device):
    i = torch.arange(n_dest, device=device).unsqueeze(1)
    j = torch.arange(n_src, device=device).unsqueeze(0)
    return i >= j


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        pos_embeddings = self.pos_emb(positions)
        token_embeddings = self.token_emb(x)
        return token_embeddings + pos_embeddings


class TransformerBlock(nn.Module):
    def __init__(self, num_heads, key_dim, embed_dim, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout_rate, batch_first=True
        )
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.dropout_1 = nn.Dropout(dropout_rate)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout_rate),
        )
        self.ln_2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        causal_mask = causal_attention_mask(seq_len, seq_len, x.device)
        attn_output, attn_weights = self.attn(
            x, x, x, attn_mask=~causal_mask.bool()
        )
        x = self.ln_1(x + self.dropout_1(attn_output))
        ffn_output = self.ffn(x)
        x = self.ln_2(x + ffn_output)
        return x, attn_weights


class GPT(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim, num_heads, key_dim, ff_dim):
        super().__init__()
        self.embed = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)
        self.transformer = TransformerBlock(num_heads, key_dim, embed_dim, ff_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        x, attn_weights = self.transformer(x)
        logits = self.lm_head(x)
        return logits, attn_weights


def train_gpt(model, dataloader, optimizer, criterion, epochs, device):
    model.to(device)
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            logits, _ = model(inputs)
            loss = criterion(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1} - Loss: {total_loss / len(dataloader):.4f}")


# train and save

def train_and_save(
    out_path: str = "model/module9_base.pt",
    vocab_size: int = 10000,
    max_len: int = 128,
    embed_dim: int = 256,
    n_heads: int = 4,
    key_dim: int = 64,
    ff_dim: int = 1024,
    batch_size: int = 32,
    epochs: int = 2,
    lr: float = 3e-4,
):

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("Using device:", device)

    print("1) load Count of Monte Cristo ...")
    tokens = load_and_tokenize()
    print("   number of token:", len(tokens))

    print("2) encode ...")
    vocab, inv_vocab, encoded = build_vocab_and_encode(tokens, vocab_size=vocab_size)
    ds = TextDataset(encoded)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    print("3) building model ...")
    model = GPT(max_len, len(vocab), embed_dim, n_heads, key_dim, ff_dim)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print("4) start training ...")
    train_gpt(model, loader, optimizer, criterion, epochs=epochs, device=device)

    print("5) saving to:", out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "vocab": vocab,
            "inv_vocab": inv_vocab,
            "config": {
                "max_len": max_len,
                "embed_dim": embed_dim,
                "n_heads": n_heads,
                "key_dim": key_dim,
                "ff_dim": ff_dim,
            },
        },
        out_path,
    )
    print("complete ✅")


if __name__ == "__main__":

    train_and_save(epochs=2)