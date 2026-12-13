"""Чтение данных без разрыва выдач."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import Slates

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("RANKING_DATA", ROOT / "data")).resolve()
SMOKE = int(os.environ.get("SMOKE", 0))
ARTIFACTS = Path(os.environ.get("RANKING_CACHE", ROOT / ".cache")).resolve() / (
    f"artifacts_smoke{SMOKE}" if SMOKE else "artifacts"
)
OUTPUT = ROOT / "output"
TEST = 8  # все дни теста обрабатываю вместе
VALID_DAY = 3
TRAIN_DAYS = {VALID_DAY: [0, 1], TEST: [0, 1, 2, 3, 4]}
PRETRAIN = dict(epochs=1, lr=6e-5, slates=10, price_weight=0.0)
FUSION = {  # три варианта дообучения одного энкодера
    "attention": dict(members=4, lr=3e-5),
    "mlp": dict(members=0, lr=3e-5),
    "attention_fast": dict(members=4, lr=8e-5),
}
TREE_WEIGHT = 0.3


def tag(*config):
    """Код настроек для имени файла."""
    return hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:6]


def save_array(path, value):
    """Заменяю файл только после полной записи массива."""
    with open(path.with_suffix(".tmp"), "wb") as file:
        np.save(file, value)
    os.replace(path.with_suffix(".tmp"), path)


KEYS = ["search_id", "item_id"]
NUMERIC = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
CATEGORICAL = ["category", "location_id"]


def read_slates(path, labeled, chunksize=90_000):
    """Блоки строк, составленные из целых выдач."""
    dtypes = {
        **dict.fromkeys(NUMERIC, "float32"),
        **dict.fromkeys(KEYS + CATEGORICAL + ["query", "title"], "string"),
        "pctr": "float64",
        "day": "int8",
    }
    if labeled:
        dtypes["target"] = "int8"
    tail = None
    for number, block in enumerate(
        pd.read_csv(path, usecols=list(dtypes), dtype=dtypes, chunksize=chunksize)
    ):
        if SMOKE and number >= SMOKE:
            break
        if tail is not None:
            block = pd.concat([tail, block], ignore_index=True)
        last = block.search_id.iloc[-1]
        tail = block[block.search_id == last]
        yield block.iloc[: len(block) - len(tail)].reset_index(drop=True)
    yield tail.reset_index(drop=True)


def build_row_store():
    titles, queries, parts = {"": 0}, {"": 0}, []
    (ARTIFACTS / "parts").mkdir(exist_ok=True)
    offset = count = 0
    for labeled, name in ((True, "train"), (False, "test")):
        for block in read_slates(DATA / f"{name}.csv.gz", labeled):
            assert block.search_id.is_monotonic_increasing and not block.duplicated(KEYS).any()
            if labeled:
                keep = (
                    block.groupby("search_id", sort=False).target.transform("max").gt(0).to_numpy()
                )
            else:
                keep = np.ones(len(block), bool)
                block["target"] = np.int8(-1)
            codes, unique = pd.factorize(block.search_id)
            parts.append(
                dict(
                    slate=codes.astype(np.int32) + offset,
                    day=block.day.to_numpy(),
                    kept=keep,
                    q=np.array(
                        [queries.setdefault(x, len(queries)) for x in block["query"].fillna("")],
                        np.int32,
                    ),
                    t=np.array(
                        [titles.setdefault(x, len(titles)) for x in block.title.fillna("")],
                        np.int32,
                    ),
                    pctr=block.pctr.to_numpy(np.float32),
                    log_price=np.log1p(block.price.to_numpy(np.float32)),
                    category=block.category.astype(int).to_numpy(np.int16),
                )
            )
            offset += len(unique)
            if keep.any():
                block[keep].to_parquet(ARTIFACTS / "parts" / f"{count:03}.parquet", index=False)
                count += 1
    store = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez(ARTIFACTS / "rows.npz", **store)
    pd.DataFrame({"text": list(titles)}).to_parquet(ARTIFACTS / "titles.parquet")
    pd.DataFrame({"text": list(queries)}).to_parquet(ARTIFACTS / "queries.parquet")


def load_rows():
    """STORE_INDEX связывает выбранные строки со всеми показами."""
    global ROWS, PARTS, TABLE, DAY, TARGET, STORE_INDEX
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if not (ARTIFACTS / "queries.parquet").exists():
        build_row_store()
    with np.load(ARTIFACTS / "rows.npz") as file:
        ROWS = {k: file[k] for k in file.files}
    PARTS = sorted((ARTIFACTS / "parts").glob("*.parquet"))
    TABLE = pd.concat(
        [pd.read_parquet(p, columns=KEYS + ["day", "target"]) for p in PARTS], ignore_index=True
    )
    DAY, TARGET = TABLE.day.to_numpy(), TABLE.target.to_numpy()
    STORE_INDEX = np.flatnonzero(ROWS["kept"])
    assert len(STORE_INDEX) == len(TABLE) and (ROWS["day"][STORE_INDEX] == DAY).all()

    summary = (
        TABLE.assign(active=TARGET > 0, contact=TARGET == 3)
        .groupby("day")
        .agg(
            выдач=("search_id", "nunique"),
            объявлений=("item_id", "size"),
            действий=("active", "sum"),
            контактов=("contact", "sum"),
        )
    )

    return summary


def rows_of(days):
    days = np.atleast_1d(days)
    return np.flatnonzero(DAY >= TEST) if TEST in days else np.flatnonzero(np.isin(DAY, days))


def slates_of(days):
    return Slates(TABLE.iloc[rows_of(days)].reset_index(drop=True))
