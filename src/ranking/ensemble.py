"""Смешивание после нормировки внутри каждой выдачи."""

import gc
import json

import numpy as np
import pandas as pd

from .data import FUSION, TREE_WEIGHT, slates_of
from .trees import RUNS, fit_trees, prediction_path


def train_all(day):
    """Обучает недостающие модели и возвращает журнал запусков."""
    if not prediction_path("trees", day).exists():
        fit_trees(day)
        gc.collect()
    for name, config in FUSION.items():
        if not prediction_path(name, day).exists():
            from .fusion import fit_fusion

            fit_fusion(name, day, **config)
    return pd.DataFrame([r for r in json.loads(RUNS.read_text()).values() if r["day"] == day])


def ensemble(day):
    slates = slates_of(day)
    fusion = np.mean(
        [slates.zscore(np.load(prediction_path(name, day))) for name in FUSION], axis=0
    )
    return (1 - TREE_WEIGHT) * slates.zscore(fusion) + TREE_WEIGHT * slates.zscore(
        np.load(prediction_path("trees", day))
    )
