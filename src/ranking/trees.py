"""Обучение LightGBM и сохранение прогнозов."""

import json
import time

import lightgbm as lgb
import numpy as np

from . import features
from .data import (
    ARTIFACTS,
    CATEGORICAL,
    FUSION,
    NUMERIC,
    PRETRAIN,
    TEST,
    TRAIN_DAYS,
    rows_of,
    save_array,
    slates_of,
    tag,
)

PRED = ARTIFACTS / "predictions"

RUNS = ARTIFACTS / "runs.json"


def prediction_path(name, day):
    config = (PRETRAIN, FUSION[name]) if name in FUSION else ()
    return PRED / f"{name}_{day}_{tag(*config)}.npy"


def log_run(name, day, score, seconds):
    runs = json.loads(RUNS.read_text()) if RUNS.exists() else {}
    quality = None if day == TEST else float(slates_of(day).ndcg(score).mean())
    runs[f"{name}_{day}"] = dict(model=name, day=day, ndcg=quality, minutes=round(seconds / 60, 1))
    RUNS.write_text(json.dumps(runs, indent=1))


def feature_matrix(index):
    values = np.empty((len(index), len(features.FEATURES)), np.float32, order="F")
    for output_column, (matrix, input_column, _) in enumerate(features.FEATURES):
        values[:, output_column] = matrix[:, input_column][index]
    return values


def fit_trees(day):
    PRED.mkdir(parents=True, exist_ok=True)
    started, train = time.time(), slates_of(TRAIN_DAYS[day])
    common = dict(
        objective="rank_xendcg",
        learning_rate=0.075,
        min_data_in_leaf=280,
        min_sum_hessian_in_leaf=4,
        lambda_l2=3.0,
        max_bin=63,
        metric="None",
        feature_fraction=0.84,
        num_threads=8,
        verbosity=-1,
        force_col_wise=True,
        deterministic=True,
    )
    variants = [
        dict(seed=42, num_leaves=15),
        dict(seed=123, num_leaves=15),
        dict(seed=71, num_leaves=23, bagging_fraction=0.8, bagging_freq=1),
    ]
    data = lgb.Dataset(
        feature_matrix(rows_of(TRAIN_DAYS[day])),
        label=np.where(train.target == 3, 2, train.target),
        group=train.size,
        feature_name=[c for _, _, c in features.FEATURES],
        params={**common, "feature_pre_filter": False},
    ).construct()
    valid, valid_x, scores = slates_of(day), feature_matrix(rows_of(day)), []
    for variant in variants:
        model = lgb.train(
            {**common, "feature_pre_filter": False, **variant}, data, num_boost_round=145
        )
        scores.append(valid.zscore(model.predict(valid_x, raw_score=True, num_threads=8)))
        model.save_model(str(ARTIFACTS / f"trees_{day}_{variant['seed']}.txt"))
    score = np.mean(scores, axis=0)
    log_run("trees", day, score, time.time() - started)
    save_array(prediction_path("trees", day), score)


def simple_trees(day):
    raw, train = (
        [features.BASE_NAMES.index(column) for column in NUMERIC + CATEGORICAL],
        slates_of(TRAIN_DAYS[day]),
    )
    train_matrix, valid_matrix = (
        np.column_stack([features.BASE[:, index][rows_of(days)] for index in raw])
        for days in (TRAIN_DAYS[day], day)
    )
    data = lgb.Dataset(
        train_matrix, label=np.where(train.target == 3, 2, train.target), group=train.size
    )
    params = dict(
        objective="rank_xendcg",
        learning_rate=0.075,
        num_leaves=15,
        min_data_in_leaf=280,
        seed=42,
        num_threads=8,
        verbosity=-1,
    )
    return lgb.train(params, data, num_boost_round=145).predict(
        valid_matrix, raw_score=True, num_threads=8
    )
