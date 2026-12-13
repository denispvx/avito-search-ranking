import numpy as np
import pandas as pd
import pytest

from ranking.metrics import Slates, random_ndcg


def make_pair():
    return Slates(pd.DataFrame(dict(search_id=["a", "a"], item_id=["2", "10"], target=[3, 1])))


def test_reversed_pair():
    discount = 1 / np.log2(3)
    expected = (1 + 3 * discount) / (3 + discount)
    assert round(expected, 3) == 0.797
    assert make_pair().ndcg([0, 1])[0] == pytest.approx(expected)


def test_string_ties_and_random_order():
    pair = make_pair()
    assert pair.ndcg([1, 1])[0] == pair.ndcg([0, 1])[0]
    assert random_ndcg(pair)[0] == pytest.approx((1 + pair.ndcg([1, 1])[0]) / 2)


def test_cutoff_and_normalization():
    slates = Slates(
        pd.DataFrame(
            dict(
                search_id=["a"] * 11 + ["b"],
                item_id=list(map(str, range(12))),
                target=[0] * 10 + [1, 3],
            )
        )
    )
    np.testing.assert_array_equal(slates.ndcg(-np.arange(12)), [0, 1])
    np.testing.assert_allclose(slates.zscore(np.ones(12)), 0)
