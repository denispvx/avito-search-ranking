"""Дистилляция pCTR по парам из запроса и заголовка."""

import gc
import math
import os
import time

os.environ["USE_HUB_KERNELS"] = "NO"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from torch import nn
from transformers import AutoModel, AutoTokenizer

from . import data
from .data import ARTIFACTS, ROOT, tag

transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.72)
    torch.backends.cuda.matmul.allow_tf32 = True

MODEL_ID, REVISION = "intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3"
ENCODER = ARTIFACTS / "encoder"


def prepare_encoder():
    from huggingface_hub import snapshot_download

    local = ROOT / ".cache" / "multilingual-e5-small"
    source = (
        local
        if (local / "model.safetensors").exists()
        else snapshot_download(
            MODEL_ID,
            revision=REVISION,
            allow_patterns=[
                "config.json",
                "tokenizer*.json",
                "special_tokens_map.json",
                "sentencepiece.bpe.model",
                "model.safetensors",
            ],
        )
    )
    tokenizer, result = AutoTokenizer.from_pretrained(source), {}
    for name, limit in (("titles", 20), ("queries", 12)):
        texts, ids = pd.read_parquet(ARTIFACTS / f"{name}.parquet").text.tolist(), []
        for i in range(0, len(texts), 50_000):
            ids += [
                np.asarray(v[:limit], np.int32)
                for v in tokenizer(texts[i : i + 50_000], add_special_tokens=False)["input_ids"]
            ]
        result[name], result[name + "_at"] = (
            np.concatenate(ids),
            np.r_[0, np.cumsum([len(v) for v in ids])],
        )
    special = [tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id]
    used = np.unique(np.r_[result["titles"], result["queries"], special])
    remap = np.zeros(used.max() + 1, np.int32)
    remap[used] = np.arange(len(used))
    model = AutoModel.from_pretrained(source).float()
    embedding = nn.Embedding(len(used), model.config.hidden_size)
    embedding.weight.data = (
        model.get_input_embeddings().weight.data[torch.from_numpy(used).long()].clone()
    )
    model.set_input_embeddings(embedding)
    model.config.vocab_size, model.config.pad_token_id = len(used), int(remap[special[2]])
    model.save_pretrained(ENCODER)
    result.update(
        titles=remap[result["titles"]], queries=remap[result["queries"]], special=remap[special]
    )
    np.savez(ARTIFACTS / "tokens.npz", **result)


def load_tokens():
    global TOKENS
    if not (ARTIFACTS / "tokens.npz").exists():
        prepare_encoder()
        gc.collect()
    with np.load(ARTIFACTS / "tokens.npz") as file:
        TOKENS = {k: file[k] for k in file.files}

    return int(max(TOKENS["titles"].max(), TOKENS["queries"].max(), TOKENS["special"].max())) + 1


def text_batch(index):
    """[CLS] запрос [SEP] заголовок [SEP] для строк общего хранилища."""
    q, t = data.ROWS["q"][index], data.ROWS["t"][index]
    q_at, t_at = TOKENS["queries_at"][q], TOKENS["titles_at"][t]
    q_len, t_len = TOKENS["queries_at"][q + 1] - q_at, TOKENS["titles_at"][t + 1] - t_at
    cls, sep, pad = TOKENS["special"]
    column = np.arange(int((q_len + t_len).max()) + 3)[None]
    ids = np.full((len(index), column.size), pad, np.int64)
    ids[:, 0] = cls
    inside = (column >= 1) & (column < 1 + q_len[:, None])
    ids[inside] = TOKENS["queries"][(q_at[:, None] + column - 1)[inside]]
    begin = (2 + q_len)[:, None]
    inside = (column >= begin) & (column < begin + t_len[:, None])
    ids[inside] = TOKENS["titles"][(t_at[:, None] + column - begin)[inside]]
    line = np.arange(len(index))
    ids[line, 1 + q_len] = sep
    ids[line, 2 + q_len + t_len] = sep
    mask = (column < (3 + q_len + t_len)[:, None]).astype(np.int64)
    return torch.from_numpy(ids).to(DEVICE), torch.from_numpy(mask).to(DEVICE)


class ParallelLinear(nn.Module):
    """Несколько независимых линейных слоёв, вычисляемых одновременно."""

    def __init__(self, members, inputs, outputs):
        super().__init__()
        bound = 1 / math.sqrt(inputs)
        self.weight = nn.Parameter(torch.empty(members, inputs, outputs).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(members, 1, outputs).uniform_(-bound, bound))

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class SlateAttentionHead(nn.Module):
    def __init__(self, members, inputs, hidden=64, heads=4):
        super().__init__()
        self.members, self.heads = members, heads
        self.input = ParallelLinear(members, inputs, hidden)
        self.query, self.key_value = (
            ParallelLinear(members, hidden, hidden),
            ParallelLinear(members, hidden, 2 * hidden),
        )
        self.middle, self.output = (
            ParallelLinear(members, 2 * hidden, hidden // 2),
            ParallelLinear(members, hidden // 2, 1),
        )
        self.drop_in, self.drop_out = nn.Dropout(0.18), nn.Dropout(0.12)

    def forward(self, x, group, size):
        z = self.drop_in(F.silu(self.input(x.unsqueeze(0).expand(self.members, -1, -1))))
        n, longest, hidden = len(size), int(size.max()), z.shape[2]
        position = torch.arange(len(group), device=x.device) - (torch.cumsum(size, 0) - size)[group]
        mask = (torch.arange(longest, device=x.device)[None] < size[:, None])[
            None, :, None, None, :
        ]

        def split(t):
            padded = t.new_zeros(self.members, n, longest, hidden)
            padded[:, group, position] = t
            return padded.view(
                self.members, n, longest, self.heads, hidden // self.heads
            ).transpose(2, 3)

        key, value = self.key_value(z).chunk(2, 2)
        context = F.scaled_dot_product_attention(
            split(self.query(z)), split(key), split(value), attn_mask=mask
        )
        context = context.transpose(2, 3).reshape(self.members, n, longest, hidden)[
            :, group, position
        ]
        return self.output(self.drop_out(F.silu(self.middle(torch.cat([z, context], 2))))).squeeze(
            2
        )


class Ranker(nn.Module):
    def __init__(self, tabular=0, members=0, hidden=64):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(ENCODER)
        width = self.encoder.config.hidden_size
        self.text_score = nn.Sequential(nn.Dropout(0.1), nn.Linear(width, 1))
        self.price = nn.Linear(width, 1)
        self.members = members
        if tabular:
            inputs = tabular + 25
            self.project = nn.Linear(width, 24)
            self.head = (
                SlateAttentionHead(members, inputs, hidden)
                if members
                else nn.Sequential(
                    nn.Linear(inputs, hidden),
                    nn.SiLU(),
                    nn.Dropout(0.18),
                    nn.Linear(hidden, hidden // 2),
                    nn.SiLU(),
                    nn.Dropout(0.12),
                    nn.Linear(hidden // 2, 1),
                )
            )

    def encode(self, ids, mask):
        state = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        return (state * mask.unsqueeze(2)).sum(1) / mask.sum(1, keepdim=True)

    def forward(self, ids, mask, tabular, group, size):
        """Прогноз по тексту и прогнозы по всем признакам."""
        pooled = self.encode(ids, mask)
        text = self.text_score(pooled).squeeze(1).float()
        with torch.autocast(DEVICE, enabled=False):
            x = torch.cat([tabular, torch.tanh(self.project(pooled.float())), text.unsqueeze(1)], 1)
            return text, self.head(x, group, size) if self.members else self.head(x).T


def members_of(size):
    return torch.from_numpy(np.repeat(np.arange(len(size)), size)).to(DEVICE)


def expand(start, size):
    return np.repeat(start - (np.cumsum(size) - size), size) + np.arange(size.sum())


def center(value, group, size):
    total = value.new_zeros(len(size)).scatter_add_(0, group, value)
    return value - (total / torch.from_numpy(size.astype(np.float32)).to(DEVICE))[group]


def linear_schedule(optimizer, steps):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1, (i + 1) / (0.06 * steps)) * max(0, 1 - i / steps)
    )


def autocast():
    return torch.autocast(DEVICE, dtype=torch.bfloat16)


def pretrain(days, epochs, lr, slates, price_weight, seed=0):
    path = (
        ARTIFACTS
        / f"pretrained_{''.join(map(str, days))}_{tag(epochs, lr, slates, price_weight, seed)}.pt"
    )
    if path.exists():
        return path
    started, checkpoint = time.time(), path.with_suffix(".ckpt")
    torch.manual_seed(seed)
    index = np.flatnonzero(np.isin(data.ROWS["day"], days))
    edge = np.flatnonzero(np.r_[True, np.diff(data.ROWS["slate"][index]) != 0])
    size, first = np.diff(np.r_[edge, len(index)]), index[edge]
    pctr = data.ROWS["pctr"].clip(1e-4, 0.999)
    logit = np.log(pctr / (1 - pctr)).astype(np.float32)
    model = Ranker().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    per_epoch = max(1, len(size) // slates)
    schedule, rng = (
        linear_schedule(optimizer, epochs * (per_epoch + 1)),
        np.random.default_rng(seed),
    )
    step, done, history = 0, 0, []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=DEVICE)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        done = state["step"]
    for _ in range(epochs):
        for batch in np.array_split(rng.permutation(len(size)), per_epoch):
            step += 1
            if step <= done:
                continue
            rows, group = expand(first[batch], size[batch]), members_of(size[batch])
            goal = center(torch.from_numpy(logit[rows]).to(DEVICE), group, size[batch]) / 0.4
            with autocast():
                pooled = model.encode(*text_batch(rows))
                score, price = model.text_score(pooled).squeeze(1), model.price(pooled).squeeze(1)
            score = center(score.float(), group, size[batch])
            loss = F.smooth_l1_loss(score, goal)
            if price_weight:
                price_goal = center(
                    torch.from_numpy(data.ROWS["log_price"][rows]).to(DEVICE), group, size[batch]
                )
                loss = loss + price_weight * F.smooth_l1_loss(
                    center(price.float(), group, size[batch]), price_goal
                )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)
            optimizer.step()
            schedule.step()
            history.append((((score - goal) ** 2).sum().detach(), (goal**2).sum()))
            if step % 1000 == 0:
                error, total = torch.tensor(history).sum(0).tolist()
                print(
                    f"дни {days}: шаг {step}/{epochs * per_epoch}, R² {1 - error / total:.3f}, {(time.time() - started) / 60:.0f} мин",
                    flush=True,
                )
                history = []
            if step % 2000 == 0:
                torch.save(
                    dict(
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        schedule=schedule.state_dict(),
                        step=step,
                    ),
                    checkpoint,
                )
    torch.save(model.state_dict(), path)
    checkpoint.unlink(missing_ok=True)
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return path
