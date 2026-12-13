"""Сравнение с соседями, рыночная цена и остаток pCTR."""

import gc
import json
import re
from collections import Counter
from functools import lru_cache
from math import fsum, log, sqrt

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

from . import data
from .data import ARTIFACTS, CATEGORICAL, NUMERIC, TEST
from .metrics import Slates

WORD = re.compile(r"[^\W_]+")
DIGITS = re.compile("[0-9]+")
LOOKALIKE = str.maketrans("авекмнорстух", "abekmhopctyx")
TRANSLIT = str.maketrans(
    dict(
        zip(
            "абвгдежзийклмнопрстуфхцчшщъыьэюя",
            "a b v g d e zh z i i k l m n o p r s t u f h c ch sh sh _ i _ e yu ya".split(),
        )
    )
)


def clean(text):
    return " ".join(WORD.findall(text.casefold().replace("ё", "е").replace("[скрыто]", " ")))


def fit_idf(queries):
    documents = [set(clean(query).split()) for query in queries]
    documents = [document for document in documents if document]
    frequency = Counter(word for document in documents for word in document)
    total = len(documents) + 1
    return {word: 1 + log(total / (count + 1)) for word, count in frequency.items()}, 1 + log(total)


def idf_overlap(query, title, idf):
    query_terms, title_terms = set(clean(query).split()), set(clean(title).split())
    if not query_terms or not title_terms:
        return np.nan
    weights, unseen = idf
    return fsum(weights.get(term, unseen) for term in query_terms & title_terms) / fsum(
        weights.get(term, unseen) for term in query_terms
    )


def fit_char_tfidf(titles):
    documents = {clean(t) for t in titles} - {""}
    options = dict(analyzer="char_wb", ngram_range=(3, 5), lowercase=False, dtype=np.float32)
    analyze = CountVectorizer(**options).build_analyzer()
    frequency = Counter()
    for document in documents:
        frequency.update(set(analyze(document)))
    kept = sorted((gram, n) for gram, n in frequency.items() if n >= 2)
    vectorizer = CountVectorizer(
        **options, vocabulary={gram: i for i, (gram, _) in enumerate(kept)}
    )
    count = np.array([n for _, n in kept], float)
    return vectorizer, (1 + np.log((len(documents) + 1) / (count + 1))).astype(np.float32)


def char_cosine(block, encoder, batch=5_000):
    vectorizer, weights = encoder
    result = np.empty(len(block), np.float32)
    for start in range(0, len(block), batch):
        part, sides = block.iloc[start : start + batch], []
        for column in ("query", "title"):
            codes, texts = pd.factorize(part[column].fillna(""), sort=False)
            matrix = vectorizer.transform(clean(text) for text in texts)
            matrix.data = (1 + np.log(matrix.data)) * weights[matrix.indices]
            sides.append(normalize(matrix, norm="l2", copy=False)[codes])
        value = np.asarray(sides[0].multiply(sides[1]).sum(axis=1)).ravel()
        value[(sides[0].getnnz(axis=1) == 0) | (sides[1].getnnz(axis=1) == 0)] = np.nan
        result[start : start + batch] = value
    return result


@lru_cache(35_000)
def parse(text):
    cleaned = clean(text)
    words, compact = cleaned.split(), cleaned.replace(" ", "")
    return (
        cleaned,
        words,
        compact,
        frozenset(DIGITS.findall(cleaned)),
        frozenset(word[:4] for word in words),
        compact.translate(LOOKALIKE),
        compact.translate(TRANSLIT),
    )


def ngrams(text, n):
    return {text[i : i + n] for i in range(len(text) - n + 1)}


TEXT_FEATURES = (
    "ql qw qc qn tl tw tc tn caps digits hidden punct recall prec stems phrase compact exact visual translit "
    "sub subvis numrec numlost numextra tri tricos bi maxfreq meanfreq central topfreq nfreq extra uniq rare"
).split()


def text_features(query, titles, pctr):
    q_clean, q_words, q_compact, q_numbers, q_stems, q_visual, q_translit = parse(query)
    q_set, q_tri, q_bi = set(q_words), ngrams(q_compact, 3), ngrams(q_clean, 2)
    parsed = [parse(parsed_title) for parsed_title in titles]
    stem_count = Counter(token for parsed_title in parsed for token in parsed_title[4])
    number_count = Counter(token for parsed_title in parsed for token in parsed_title[3])
    top_count = Counter(token for index in np.argsort(-pctr)[:5] for token in parsed[index][4])
    n_words = max(len(q_set), 1)
    for raw, (text, words, compact, numbers, stems, visual, translit) in zip(titles, parsed):
        matched, title_trigrams = set(words) & q_set, ngrams(compact, 3)
        common, extra, hits = len(q_tri & title_trigrams), stems - q_stems, len(numbers & q_numbers)
        rarity = [stem_count[token] - 1 for token in extra]
        yield (
            len(query),
            len(q_words),
            len(q_compact),
            len(q_numbers),
            len(raw),
            len(words),
            len(compact),
            len(numbers),
            sum(c.isupper() for c in raw),
            sum(c.isdigit() for c in raw),
            int("[скрыто]" in raw),
            len(raw) - len(text),
            len(matched) / n_words,
            len(matched) / max(1, len(set(words))),
            len(stems & q_stems) / max(1, len(q_stems)),
            text.find(q_clean),
            compact.find(q_compact),
            int(q_compact == compact),
            int(q_visual in visual),
            int(q_translit in translit),
            sum(token in compact for token in q_set) / n_words,
            sum(token.translate(LOOKALIKE) in visual for token in q_set) / n_words,
            hits / max(1, len(q_numbers)),
            len(q_numbers) - hits,
            len(numbers) - hits,
            common / max(1, len(q_tri)),
            common / sqrt(max(1, len(q_tri) * len(title_trigrams))),
            len(q_bi & ngrams(text, 2)) / max(1, len(q_bi)),
            max(rarity, default=0),
            sum(rarity) / max(1, len(rarity)),
            sum(stem_count[token] for token in stems) / max(1, len(stems)),
            sum(top_count[token] for token in extra) / max(1, len(extra)),
            sum(number_count[token] for token in numbers - q_numbers),
            len(extra),
            sum(token == 0 for token in rarity),
            sum(token in stems for token in q_stems if stem_count[token] < len(titles) * 0.5),
        )


def slate_features(block, idf, encoder):
    search_ids = block.search_id
    slates = block.groupby("search_id", sort=False)
    features = {column: block[column] for column in NUMERIC}
    for column in CATEGORICAL:
        features[column] = block[column].astype(float)
    pairs = zip(block["query"].fillna(""), block.title.fillna(""))
    features["query_title_overlap"] = pd.Series(
        [idf_overlap(q, t, idf) for q, t in pairs], dtype="float32"
    )
    features["char_tfidf_cosine"] = pd.Series(char_cosine(block, encoder))
    features["pctr_rank"] = slates.pctr.rank(pct=True)
    median_price = slates.price.transform("median")
    features["price_vs_search_median"] = block.price / median_price.where(median_price > 0)
    for column in ("char_tfidf_cosine", "query_title_overlap"):
        grouped = features[column].groupby(search_ids, sort=False)
        features[column + "rank"], features[column + "gap"], features[column + "dev"] = (
            grouped.rank(pct=True),
            features[column] - grouped.transform("max"),
            features[column] - grouped.transform("mean"),
        )

    queries, titles, pctr = (
        block["query"].fillna("").to_numpy(),
        block.title.fillna("").to_numpy(),
        block.pctr.to_numpy(),
    )
    edges, values = (
        np.r_[0, np.cumsum(slates.size().to_numpy())],
        np.empty((len(block), len(TEXT_FEATURES)), np.float32),
    )
    for start, stop in zip(edges[:-1], edges[1:]):
        values[start:stop] = list(
            text_features(queries[start], titles[start:stop], pctr[start:stop])
        )
    features.update(
        {column: pd.Series(values[:, start]) for start, column in enumerate(TEXT_FEATURES)}
    )

    features["size"] = slates.pctr.transform("size")
    features["same_title"] = block.groupby(["search_id", "title"]).pctr.transform("size")
    features["same_price"] = block.groupby(["search_id", "price"]).pctr.transform("size")
    features["same_age"] = block.groupby([search_ids, block.item_age_days.round(1)]).pctr.transform(
        "size"
    )
    features["title_cheap"] = block.price / block.groupby(
        [search_ids, block.title]
    ).price.transform("median").clip(lower=1)
    features["title_p"] = block.pctr - block.groupby([search_ids, block.title]).pctr.transform(
        "mean"
    )
    for column, name in (
        ("pctr", "p"),
        ("price", "cost"),
        ("item_age_days", "age"),
        ("user_logcat_views_7d", "catv"),
    ):
        values_by_row = block[column] if name == "p" else np.log1p(block[column])
        grouped = values_by_row.groupby(search_ids, sort=False)
        features[name + "rank"], features[name + "gap"], features[name + "dev"] = (
            grouped.rank(pct=True),
            values_by_row - grouped.transform("max"),
            values_by_row - grouped.transform("median"),
        )
        features[name + "sd"] = grouped.transform("std")
        features[name + "z"] = features[name + "dev"] / features[name + "sd"].clip(lower=0.0001)
    features["round"] = sum(
        (block.price % multiple == 0).astype(float)
        for multiple in (5, 10, 50, 100, 500, 1000, 5000, 10000)
    )
    features["absfit"] = block.price_vs_user_logcat_median_7d.abs()
    features["fitrank"] = features["absfit"].groupby(search_ids).rank(pct=True)
    features["loggap"] = (
        block.user_logcat_hours_since_view - slates.user_logcat_hours_since_view.transform("min")
    )
    features["samecat"] = block.groupby([search_ids, block.user_logcat_views_7d]).pctr.transform(
        "size"
    )
    features["agedist"] = (block.item_age_days - block.item_age_days.round()).abs()
    by_age = block.item_age_days.sort_values()
    grouped = by_age.groupby(search_ids, sort=False)
    features["neardays"] = pd.concat([grouped.diff().abs(), grouped.diff(-1).abs()], axis=1).min(
        axis=1
    )
    features["agehour"] = (block.item_age_days * 24) % 24
    for column in ("tricos", "tri", "recall", "central", "tl", "stems", "numextra"):
        grouped = features[column].groupby(search_ids, sort=False)
        features[column + "rank"], features[column + "gap"] = (
            grouped.rank(pct=True),
            features[column] - grouped.transform("max"),
        )
    return pd.DataFrame(
        {k: values_by_row.astype("float32") for k, values_by_row in features.items()},
        index=block.index,
    )


def save_block(name, columns):
    np.save(
        ARTIFACTS / f"{name}.npy",
        np.column_stack([np.asarray(v, np.float32) for v in columns.values()]),
    )
    (ARTIFACTS / f"{name}.json").write_text(json.dumps(list(columns)))


def load_block(name):
    return np.load(ARTIFACTS / f"{name}.npy", mmap_mode="r"), json.loads(
        (ARTIFACTS / f"{name}.json").read_text()
    )


def build_slate_block():
    train = data.ROWS["day"] < TEST
    first = np.r_[True, np.diff(data.ROWS["slate"]) != 0] & train
    queries, titles = (
        pd.read_parquet(ARTIFACTS / f"{n}.parquet").text.to_numpy() for n in ("queries", "titles")
    )
    idf = fit_idf(queries[data.ROWS["q"][first]])
    encoder = fit_char_tfidf(titles[np.unique(data.ROWS["t"][train])])
    del queries, titles
    matrix, names, offset = None, None, 0
    for path in data.PARTS:
        block = slate_features(pd.read_parquet(path), idf, encoder)
        if matrix is None:
            names = list(block)
            matrix = np.lib.format.open_memmap(
                ARTIFACTS / "slate.npy",
                mode="w+",
                dtype="float32",
                shape=(len(data.TABLE), len(names)),
                fortran_order=True,
            )
        matrix[offset : offset + len(block)] = block.to_numpy()
        offset += len(block)
    assert offset == len(data.TABLE)
    matrix.flush()
    (ARTIFACTS / "slate.json").write_text(json.dumps(names))


def price_tokens(text):
    category, title = text.split("\t", 1)
    words = WORD.findall(title.lower().replace("ё", "е"))[:16]
    return (
        [category]
        + words
        + [w[:5] + "*" for w in words if len(w) > 5]
        + [a + " " + b for a, b in zip(words, words[1:])]
        + [category + "|" + w[:6] for w in words[:6]]
    )


def build_market_price():
    key, row = np.unique(
        data.ROWS["t"].astype(np.int64) * 1000 + data.ROWS["category"], return_inverse=True
    )
    price, valid = data.ROWS["log_price"], data.ROWS["log_price"] > np.log1p(5)
    count = np.bincount(row[valid], minlength=len(key))
    known = np.flatnonzero(count)
    target = (np.bincount(row[valid], price[valid], len(key))[known] / count[known]).astype(
        np.float32
    )
    titles = pd.read_parquet(ARTIFACTS / "titles.parquet").text
    hashing = HashingVectorizer(
        analyzer=price_tokens, n_features=2**20, norm="l2", alternate_sign=False, dtype=np.float32
    )

    def encode(index, batch=200_000):
        blocks = (index[s : s + batch] for s in range(0, len(index), batch))
        return sp.vstack(
            [
                hashing.transform(
                    [f"{c}\t{t}" for c, t in zip(key[i] % 1000, titles.take(key[i] // 1000))]
                )
                for i in blocks
            ],
            format="csr",
        )

    def half(index):
        return ((key[index] // 1000 * 2654435761) % 4294967296 // 65536) % 2

    needed, back = np.unique(row[data.STORE_INDEX], return_inverse=True)
    prediction = np.empty(len(needed))
    for fold in (0, 1):
        train = half(known) != fold
        model = Ridge(alpha=1.5, solver="sag", max_iter=20, tol=1e-3, random_state=0).fit(
            encode(known[train]), target[train]
        )
        mine = np.flatnonzero(half(needed) == fold)
        prediction[mine] = model.predict(encode(needed[mine]))
    actual, expected = price[data.STORE_INDEX], prediction[back]
    residual = actual - expected

    def by(v):
        return pd.Series(v).groupby(ALL_SLATES.group)

    history = np.log1p(BASE[:, BASE_NAMES.index("user_logcat_median_view_price_7d")])
    save_block(
        "market_price",
        dict(
            mp_hat=expected,
            mp_res=residual,
            mp_res_rank=by(residual).rank(pct=True),
            mp_hat_dev=expected - by(expected).transform("median"),
            mp_res_dev=residual - by(residual).transform("median"),
            mp_hat_rank=by(expected).rank(pct=True),
            mp_abs=np.abs(residual),
            mp_vs_user=expected - history,
        ),
    )
    print("корреляция прогноза с логарифмом цены:", round(np.corrcoef(expected, actual)[0, 1], 3))


PCTR_DERIVED = {"pctr", "pctr_rank", "prank", "pgap", "pdev", "psd", "pz", "topfreq", "title_p"}


def build_pctr_residual():
    pctr = np.asarray(BASE[:, BASE_NAMES.index("pctr")], float).clip(1e-4, 0.999)
    logit = np.log(pctr / (1 - pctr))
    target = logit - ALL_SLATES.mean(logit)
    columns = [source for source, column in enumerate(BASE_NAMES) if column not in PCTR_DERIVED]
    matrix = np.empty((len(data.TABLE), len(columns)), np.float32, order="F")
    for destination, source in enumerate(columns):
        matrix[:, destination] = BASE[:, source]
    dataset = lgb.Dataset(
        matrix,
        label=target,
        params=dict(max_bin=63, verbosity=-1, num_threads=8),
        free_raw_data=False,
    ).construct()
    fold = np.random.default_rng(0).integers(0, 4, len(ALL_SLATES.size))[ALL_SLATES.group]
    expected = np.zeros(len(data.TABLE))
    params = dict(
        objective="l2",
        learning_rate=0.1,
        num_leaves=63,
        min_data_in_leaf=200,
        feature_fraction=0.6,
        num_threads=8,
        verbosity=-1,
        seed=0,
    )
    for fold_number in range(4):
        model = lgb.train(
            params, dataset.subset(np.flatnonzero(fold != fold_number)), num_boost_round=400
        )
        held_out = np.flatnonzero(fold == fold_number)
        expected[held_out] = model.predict(matrix[held_out], num_threads=8)
    residual = target - expected

    def rank(v):
        return pd.Series(v).groupby(ALL_SLATES.group).rank(pct=True)

    save_block(
        "pctr_residual",
        dict(
            lp_hat=expected,
            lp_res=residual,
            lp_res_rank=rank(residual),
            lp_hat_rank=rank(expected),
            lp_res_z=ALL_SLATES.zscore(residual),
            lp_res_gap=residual - np.maximum.reduceat(residual, ALL_SLATES.start)[ALL_SLATES.group],
            slate_p=ALL_SLATES.mean(pctr),
        ),
    )
    print(
        "доля дисперсии pCTR, объяснённая видимыми полями:",
        round(1 - (residual**2).mean() / (target**2).mean(), 3),
    )


def load_features():
    """Читаю признаки с диска по столбцам, чтобы не копировать всю таблицу."""
    global BASE, BASE_NAMES, ALL_SLATES, FEATURES
    if not (ARTIFACTS / "slate.json").exists():
        build_slate_block()
        parse.cache_clear()
        gc.collect()
    BASE, BASE_NAMES = load_block("slate")
    ALL_SLATES = Slates(data.TABLE)
    for name, build in (
        ("pctr_residual", build_pctr_residual),
        ("market_price", build_market_price),
    ):
        if not (ARTIFACTS / f"{name}.json").exists():
            build()
            gc.collect()
    FEATURES = [(BASE, i, c) for i, c in enumerate(BASE_NAMES)]
    for name in ("pctr_residual", "market_price"):
        matrix, names = load_block(name)
        FEATURES += [(matrix, i, c) for i, c in enumerate(names)]

    return [name for _, _, name in FEATURES]
