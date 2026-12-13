"""Сверка пар с образцом, упаковка и проверка всех позиций."""

import base64
import hashlib
import subprocess
import sys
import zlib

import numpy as np
import pandas as pd

from .data import DATA, KEYS, OUTPUT


def align_answer(answer, sample):
    if len(answer) != len(sample) or answer[KEYS].isna().any().any():
        raise ValueError("Неверное число пар или пропущен идентификатор")
    aligned = sample[KEYS].merge(answer, on=KEYS, how="left", validate="one_to_one")
    if not np.isfinite(aligned.score).all():
        raise ValueError("Пропущен прогноз или получено бесконечное значение")
    return aligned


def verify_positions(answer, packed):
    check = answer.sort_values(KEYS).reset_index(drop=True)
    check["position"] = check.groupby("search_id").cumcount()
    sizes = check.groupby("search_id").size()
    top = (
        check.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
        .groupby("search_id")
        .head(10)
    )
    header, _, body = packed.read_text("ascii").splitlines()
    assert header == "BOOTCAMP-TOP10-1" and sizes.max() <= 256
    np.testing.assert_array_equal(
        np.frombuffer(zlib.decompress(base64.b64decode(body, validate=True)), "u1"),
        top.position.to_numpy(),
    )
    print(f"{packed.name}: выдач {len(sizes):,}, позиций {len(top):,}, пар {len(answer):,}")

    return hashlib.sha256(packed.read_bytes()).hexdigest()


def export_answer(answer):
    OUTPUT.mkdir(exist_ok=True)
    sample = pd.read_csv(DATA / "sample_submission.csv", usecols=KEYS, dtype="string")
    aligned = align_answer(answer, sample)
    aligned.to_csv(OUTPUT / "submission.csv", index=False)
    packed = OUTPUT / "submission.txt"
    temporary = OUTPUT / "submission.new"
    temporary.unlink(missing_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(DATA / "pack_submission.py"),
            str(OUTPUT / "submission.csv"),
            "--candidates",
            str(DATA / "test.csv.gz"),
            "--output",
            str(temporary),
        ],
        check=True,
        capture_output=True,
    )
    digest = verify_positions(aligned, temporary)
    temporary.replace(packed)
    return digest
