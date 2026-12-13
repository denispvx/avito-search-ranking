import numpy as np
import pandas as pd

from ranking.data import NUMERIC, read_slates
from ranking.features import clean, fit_char_tfidf, fit_idf, slate_features


def sample():
    frame = pd.DataFrame(
        dict(
            search_id=["a", "a", "b", "b"],
            item_id=["1", "2"] * 2,
            category="1",
            location_id="2",
            day=1,
            query=["ёж 5"] * 4,
            title=["Еж 5", "Еж 6", "Еж 5", None],
            **dict.fromkeys(NUMERIC, 1.0),
        )
    )
    frame["price"] = [10.0, 30.0, 150.0, 50.0]
    frame["pctr"] = [0.8, 0.4, 0.1, 0.2]
    return frame


def test_local_features():
    frame = sample()
    features = slate_features(frame, fit_idf(frame["query"]), fit_char_tfidf(frame.title.dropna()))
    assert features.shape == (4, 109)
    assert clean("ЁЖ [скрыто] 5") == "еж 5"
    np.testing.assert_allclose(features.pctr_rank, [1, 0.5, 0.5, 1])
    np.testing.assert_allclose(features.price_vs_search_median, [0.5, 1.5, 1.5, 0.5])
    assert np.isnan(features.query_title_overlap.iloc[-1])
    assert features.numrec.tolist() == [1, 0, 1, 0]


def test_chunks_do_not_split_searches(tmp_path):
    path = tmp_path / "rows.csv"
    sample().to_csv(path, index=False)
    blocks = [block for block in read_slates(path, False, 3) if not block.empty]
    assert [block.search_id.tolist() for block in blocks] == [
        ["a", "a"],
        ["b", "b"],
    ]
