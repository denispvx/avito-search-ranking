import base64
import zlib

import numpy as np
import pandas as pd
import pytest

from ranking.submission import align_answer, verify_positions


def example():
    return pd.DataFrame(dict(search_id=["a", "a"], item_id=["2", "10"], score=[0.8, 0.8]))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite(bad):
    answer = example()
    answer.loc[0, "score"] = bad
    with pytest.raises(ValueError):
        align_answer(answer, example())


def test_duplicate_and_missing():
    answer = example()
    for ids in (["1", "1"], ["1", "2"]):
        with pytest.raises(ValueError):
            align_answer(answer.assign(item_id=ids), answer)


def test_lexicographic_top(tmp_path):
    packed = tmp_path / "answer.txt"
    body = base64.b64encode(zlib.compress(bytes([0, 1]))).decode()
    packed.write_text("BOOTCAMP-TOP10-1\nfingerprint\n" + body, encoding="ascii")
    answer = example()
    assert len(verify_positions(answer, packed)) == 64
    with pytest.raises(AssertionError):
        verify_positions(answer.assign(score=[1, 0]), packed)
