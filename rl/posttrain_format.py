# rl/posttrain_format.py
import os
import random
from typing import List, Dict

import torch
import torch.nn.functional as F
from torch.optim import Adam

from app.module9_gpt import GPT, load_and_tokenize, build_vocab_and_encode


# format

FORMAT_PREFIX = "That is a great question!"
FORMAT_SUFFIX = " .Let me know if you have any other questions!"


# reward

def compute_reward(text: str) -> float:

    t = text.strip()
    r = 0.0

    if t.startswith(FORMAT_PREFIX):
        r += 1.0
    if t.endswith(FORMAT_SUFFIX):
        r += 1.0

    n_tokens = len(t.split())
    if 20 <= n_tokens <= 80:
        r += 0.5

    return r


# token to text

def tokens_to_text(tokens: List[int], inv_vocab: Dict[int, str]) -> str:
    return " ".join(inv_vocab.get(t, "<UNK>") for t in tokens)


def sample_sequence(
    model: GPT,
    start_tokens: List[int],
    max_new_tokens: int,
    device: torch.device,
    max_len: int,
) -> (List[int], torch.Tensor):

    model.eval()
    generated = start_tokens[:]  
    logprob_sum = 0.0

    for _ in range(max_new_tokens):
    
        context = generated[-max_len:]
        x = torch.tensor([context], dtype=torch.long, device=device)  

        logits, _ = model(x)                
        last_logits = logits[0, -1]         
        probs = F.softmax(last_logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        token = dist.sample()
        logprob = dist.log_prob(token)

        generated.append(token.item())
        logprob_sum += logprob

    return generated, logprob_sum


# RL

def main(
    base_ckpt_path: str = "model/module9_base.pt",
    out_path: str = "model/module9_rl.pt",
    steps: int = 400,
    lr: float = 1e-5,
    max_new_tokens: int = 20,
):

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("Using device:", device)

    # 1) load
    print(f"Loading base checkpoint from {base_ckpt_path} ...")
    ckpt = torch.load(base_ckpt_path, map_location=device)

    vocab = ckpt["vocab"]
    inv_vocab = ckpt["inv_vocab"]
    config = ckpt["config"]
    vocab_size = len(vocab)

    max_len = config["max_len"]
    embed_dim = config["embed_dim"]
    n_heads = config["n_heads"]
    key_dim = config["key_dim"]
    ff_dim = config["ff_dim"]

    # 2) GPT
    model = GPT(
        max_len=max_len,
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=n_heads,
        key_dim=key_dim,
        ff_dim=ff_dim,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.train()
    print("Base GPT loaded.")

    optimizer = Adam(model.parameters(), lr=lr)

    # 3) encoded token
    print("Loading and encoding original text for prompts ...")
    tokens = load_and_tokenize()
    _, _, encoded = build_vocab_and_encode(tokens, vocab_size=vocab_size)

    baseline = 0.0  

    print("Start RL post-training ...")
    for step in range(1, steps + 1):
        # 3a) prompt
        if len(encoded) <= max_len:
            start_idx = 0
        else:
            start_idx = random.randint(0, len(encoded) - max_len - 1)

        prompt_tokens = encoded[start_idx:start_idx + 5] 

        # 3b) generate
        gen_tokens, logprob_sum = sample_sequence(
            model=model,
            start_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            device=device,
            max_len=max_len,
        )

        # 3c) compute reward
        text = tokens_to_text(gen_tokens, inv_vocab)

        reward = compute_reward(text)

        # 3d) REINFORCE: loss = - (reward - baseline) * log P(a|s)
        advantage = reward - baseline
        loss = -advantage * logprob_sum

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 3e) update baseline
        baseline = 0.9 * baseline + 0.1 * reward

        if step % 20 == 0:
            print(
                f"[step {step}/{steps}] "
                f"loss={loss.item():.4f}  reward={reward:.3f}  baseline={baseline:.3f}"
            )
            print("sample text (truncated):")
            print(text[:200], "...")
            print("-" * 60)

    # 4) save
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "vocab": vocab,
            "inv_vocab": inv_vocab,
            "config": config,
        },
        out_path,
    )
    print(f"RL post-training finished. Saved to {out_path} ✅")


if __name__ == "__main__":

    main(steps=300)