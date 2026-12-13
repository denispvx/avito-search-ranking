"""Обучение E5 вместе с табличными признаками."""

import gc
import time

import numpy as np
import torch
from torch import nn

from . import data, features
from .data import ARTIFACTS, PRETRAIN, TRAIN_DAYS, rows_of, save_array, slates_of
from .encoder import (
    DEVICE,
    Ranker,
    autocast,
    center,
    expand,
    linear_schedule,
    members_of,
    pretrain,
    text_batch,
)
from .trees import PRED, log_run, prediction_path

NOT_FOR_NETWORK = {"location_id", "category", "prank", "agehour", "agedist"}


def network_inputs(train, valid):
    """Среднее и стандартное отклонение считаю по обучающим строкам."""
    columns = [feature for feature in features.FEATURES if feature[2] not in NOT_FOR_NETWORK]
    train_values, valid_values = (
        np.empty((len(train), len(columns)), np.float16),
        np.empty((len(valid), len(columns)), np.float16),
    )
    for destination, (matrix, source, name) in enumerate(columns):
        whole = np.asarray(matrix[:, source])
        train_column, valid_column = whole[train], whole[valid]
        if (
            name != "price_vs_user_logcat_median_7d"
            and np.nanmin(train_column) >= 0
            and np.nanmax(train_column) > 5
        ):
            train_column, valid_column = (
                np.log1p(train_column),
                np.log1p(np.maximum(valid_column, 0)),
            )
        if name == "user_item_hours_since_view":
            train_column, valid_column = (
                np.nan_to_num(train_column, nan=6.0),
                np.nan_to_num(valid_column, nan=6.0),
            )
        mean, deviation = np.nanmean(train_column), max(0.001, np.nanstd(train_column))
        train_values[:, destination] = np.nan_to_num((train_column - mean) / deviation).clip(-4, 4)
        valid_values[:, destination] = np.nan_to_num((valid_column - mean) / deviation).clip(-4, 4)
    return torch.from_numpy(train_values).to(DEVICE), torch.from_numpy(valid_values).to(DEVICE)


def listwise_loss(score, gain, group, count):
    """score имеет форму (головы, объявления)."""
    score = score.clamp(-12, 12)
    log_sum = torch.log(
        score.new_zeros(len(score), count).scatter_add_(
            1, group[None].expand(len(score), -1), score.exp()
        )
    )
    return ((log_sum[:, group] - score) * gain).sum() / count / len(score)


def fit_fusion(name, day, members, lr, slates=8, head_lr=3e-3, seed=0):
    PRED.mkdir(parents=True, exist_ok=True)
    weights = pretrain(TRAIN_DAYS[day], **PRETRAIN)
    started = time.time()
    torch.manual_seed(seed)
    train_rows, valid_rows = rows_of(TRAIN_DAYS[day]), rows_of(day)
    x, v = network_inputs(train_rows, valid_rows)
    train, valid = slates_of(TRAIN_DAYS[day]), slates_of(day)
    gain = torch.tensor(train.target / train.ideal[train.group], dtype=torch.float32, device=DEVICE)
    train_text, valid_text = data.STORE_INDEX[train_rows], data.STORE_INDEX[valid_rows]
    model = Ranker(x.shape[1], members).to(DEVICE)
    model.load_state_dict(torch.load(weights, map_location=DEVICE), strict=False)
    new = [p for n, p in model.named_parameters() if n.startswith(("project", "head"))]
    old = [p for n, p in model.named_parameters() if not n.startswith(("project", "head", "price"))]
    optimizer = torch.optim.AdamW(
        [
            dict(params=old, lr=lr, weight_decay=0.01),
            dict(params=new, lr=head_lr, weight_decay=0.025),
        ]
    )
    steps = max(1, len(train.size) // slates)
    schedule = linear_schedule(optimizer, steps)
    average = [p.detach().clone() for p in model.parameters()]
    checkpoint, done = prediction_path(name, day).with_suffix(".ckpt"), 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=DEVICE)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        average, done = state["average"], state["step"]
    model.train()
    for step, batch in enumerate(
        np.array_split(np.random.default_rng(seed).permutation(len(train.size)), steps), 1
    ):
        if step <= done:
            continue
        size = train.size[batch]
        rows, group = expand(train.start[batch], size), members_of(size)
        on_device = torch.from_numpy(rows).to(DEVICE)
        with autocast():
            text, score = model(
                *text_batch(train_text[rows]),
                x[on_device].float(),
                group,
                torch.from_numpy(size).to(DEVICE),
            )
        loss = listwise_loss(
            score.float(), gain[on_device], group, len(batch)
        ) + 0.5 * listwise_loss(text[None], gain[on_device], group, len(batch))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 2.0)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(average, list(model.parameters()), 0.003)
        if step % 1000 == 0 or step == steps:
            torch.save(
                dict(
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    schedule=schedule.state_dict(),
                    average=average,
                    step=step,
                ),
                checkpoint,
            )
            print(
                f"{name}, день {day}: шаг {step}/{steps}, {(time.time() - started) / 60:.0f} мин",
                flush=True,
            )
    with torch.no_grad():
        for p, a in zip(model.parameters(), average):
            p.copy_(a)
    del average, optimizer
    torch.cuda.empty_cache()
    model.eval()
    result = []
    with torch.no_grad():
        for s in range(0, len(valid.size), 40):
            size = valid.size[s : s + 40]
            rows, group = slice(valid.start[s], valid.start[s] + size.sum()), members_of(size)
            with autocast():
                _, score = model(
                    *text_batch(valid_text[rows]),
                    v[rows].float(),
                    group,
                    torch.from_numpy(size).to(DEVICE),
                )
            result.append(
                torch.stack([center(member, group, size) for member in score.float()]).mean(0).cpu()
            )
    score = torch.cat(result).numpy().astype(float)
    assert np.isfinite(score).all() and len(score) == len(valid_rows)
    torch.save(
        {n: p.detach().half().cpu() for n, p in model.named_parameters()},
        ARTIFACTS / f"{name}_{day}.pt",
    )
    log_run(name, day, score, time.time() - started)
    save_array(prediction_path(name, day), score)
    checkpoint.unlink(missing_ok=True)
    print(f"{name}, день {day}: {(time.time() - started) / 60:.0f} мин", flush=True)
    del model, x, v
    gc.collect()
    torch.cuda.empty_cache()
