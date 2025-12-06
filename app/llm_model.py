import re
from typing import Dict, List

import torch
import torch.nn.functional as F

from app.module9_gpt import GPT


class LLMModel:

    def __init__(self, ckpt_path: str = "model/module9_rl.pt"):

        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        print("[LLMModel] Using device:", self.device)

        print(f"[LLMModel] Loading checkpoint from {ckpt_path} ...")
        ckpt = torch.load(ckpt_path, map_location=self.device)

        self.vocab: Dict[str, int] = ckpt["vocab"]
        self.inv_vocab: Dict[int, str] = ckpt["inv_vocab"]
        config = ckpt["config"]

        self.max_len = config["max_len"]
        embed_dim = config["embed_dim"]
        n_heads = config["n_heads"]
        key_dim = config["key_dim"]
        ff_dim = config["ff_dim"]
        vocab_size = len(self.vocab)

        # gpt
        self.model = GPT(
            max_len=self.max_len,
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=n_heads,
            key_dim=key_dim,
            ff_dim=ff_dim,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        print("[LLMModel] Model loaded and ready.")

        # save
        self.unk_id = self.vocab["<UNK>"]

    # text to token

    def _text_to_tokens(self, text: str) -> List[int]:

        text = text.lower()
        text = re.sub(r"[^a-zA-Z0-9\\s]", " ", text)
        text = re.sub(r"\\s+", " ", text)
        tokens = text.split()
        ids = [self.vocab.get(w, self.unk_id) for w in tokens]
        return ids

    def _tokens_to_text(self, ids: List[int]) -> str:
        words = [self.inv_vocab.get(i, "<UNK>") for i in ids]
        return " ".join(words)

    # generate

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 30) -> str:

        self.model.eval()

        prompt_ids = self._text_to_tokens(prompt)
        if not prompt_ids:
            
            prompt_ids = [self.unk_id]

        # max_len token 
        context = prompt_ids[-self.max_len :]

        generated = context[:]

        for _ in range(max_new_tokens):
            x = torch.tensor([generated[-self.max_len :]], dtype=torch.long, device=self.device)
            logits, _ = self.model(x)  
            last_logits = logits[0, -1]  
            probs = F.softmax(last_logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            token = dist.sample()
            generated.append(token.item())

        text = self._tokens_to_text(generated)
        return text