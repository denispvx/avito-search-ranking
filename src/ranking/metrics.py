"""Метрика на выдачах с действием. Строки одной выдачи должны идти подряд."""

import numpy as np
import pandas as pd


class Slates:
    def __init__(self, table):
        search = table.search_id.to_numpy()
        self.start = np.flatnonzero(np.r_[True, search[1:] != search[:-1]])
        self.size = np.diff(np.r_[self.start, len(table)])
        self.group = np.repeat(np.arange(len(self.size)), self.size)
        self.position = np.arange(len(table)) - self.start[self.group]
        self.discount = np.where(self.position < 10, 1 / np.log2(self.position + 2), 0)
        self.tie = pd.factorize(table.item_id, sort=True)[0]
        self.target = table.target.to_numpy(float)
        self.ideal = (
            self.dcg(self.order(self.target))
            if (self.target >= 0).all()
            else np.full(len(self.size), np.nan)
        )

    def order(self, score):
        return np.lexsort((self.tie, -np.asarray(score, float), self.group))

    def dcg(self, order):
        return np.add.reduceat(self.target[order] * self.discount, self.start)

    def ndcg(self, score):
        return self.dcg(self.order(score)) / self.ideal

    def mean(self, value):
        return (np.add.reduceat(value, self.start) / self.size)[self.group]

    def zscore(self, score):
        score = np.asarray(score, float)
        centered = score - self.mean(score)
        return centered / np.maximum(np.sqrt(self.mean(centered**2)), 1e-8)


def random_ndcg(slates):
    cumulative = np.r_[0, np.cumsum(1 / np.log2(np.arange(10) + 2))]
    return (
        np.add.reduceat(slates.target, slates.start)
        / slates.size
        * cumulative[np.minimum(slates.size, 10)]
        / slates.ideal
    )


def cluster_bootstrap(value, cluster, repeats=2000, seed=0):
    code = pd.factorize(cluster)[0]
    total, count = np.bincount(code, value), np.bincount(code)
    draw = np.random.default_rng(seed).integers(0, len(total), (repeats, len(total)))
    return np.quantile(total[draw].sum(1) / count[draw].sum(1), [0.025, 0.975])
