"""Self-test for brief/brief.py: check each function with plain assert statements.

Run from the repository root with:

    .venv\\Scripts\\python.exe brief\\test_brief.py

When every check passes it prints one line, "brief self-test: N checks passed", and exits with code 0. A
failing check raises AssertionError naming the check, so the process exits with a non-zero code.
"""
import json
import math
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import brief

_CHECKS = 0

LEVELS = ["assets_dividends", "earnings", "revenue_business", "price_chart", "story_macro", "emotion_only"]
LEVELS_WITH_NONE = LEVELS + ["none"]


def _check(condition, message):
    """Count one check and fail with message, which names the check, when condition is false."""
    global _CHECKS
    _CHECKS += 1
    assert condition, message


def _vectorizers():
    """The smallest vectorizers object the format rules allow, shared by sentiment and levels."""
    return {
        "vocab_size_requested": 1,
        "fitted_on": "train",
        "fitted_on_n_posts": 0,
        "text": "clean_text",
        "storage": "sparse float32",
        "count": {"vocab_size": 0},
        "tfidf": {"vocab_size": 0},
        "word2vec": {
            "algorithm": "averaged word vectors",
            "vector_size": 1,
            "window": 1,
            "min_count": 1,
            "epochs": 1,
            "vocab_size": 0,
            "fitted_on_n_posts": 0,
            "unknown_words": "skipped",
            "n_posts_all_zero": {"train": 0, "validation": 0, "test": 0},
        },
    }


def _sentiment_split():
    """The smallest sentiment.split object: class counts and shares keyed by "0" and "2"."""
    class_counts = {"0": 0, "2": 0}
    class_shares = {"0": None, "2": None}
    return {
        "seed": 0,
        "fractions": {"train": 0.8, "validation": 0.1, "test": 0.1},
        "stratified_by": "label",
        "n_posts": {"train": 0, "validation": 0, "test": 0},
        "class_counts": {part: dict(class_counts) for part in ("train", "validation", "test")},
        "class_shares": {part: dict(class_shares) for part in ("train", "validation", "test")},
        "n_has_ticker": {"train": 0, "validation": 0, "test": 0},
    }


def _levels_split():
    """The smallest levels.split object: class counts and shares keyed by the seven classes."""
    counts = {name: 0 for name in LEVELS_WITH_NONE}
    shares = {name: None for name in LEVELS_WITH_NONE}
    return {
        "seed": 0,
        "fractions": {"train": 0.8, "validation": 0.1, "test": 0.1},
        "stratified_by": "level",
        "n_posts": {"train": 0, "validation": 0, "test": 0},
        "class_counts": {part: dict(counts) for part in ("train", "validation", "test")},
        "class_shares": {part: dict(shares) for part in ("train", "validation", "test")},
        "n_has_ticker": {"train": 0, "validation": 0, "test": 0},
    }


def _level_review():
    """The smallest level_review object: nobody reviewed anything, every share is null."""
    return {
        "source": "",
        "reviewer": "a person",
        "n_reviewed": 0,
        "agreement": None,
        "weighted_agreement": None,
        "by_prelabel": {name: {"n": 0, "agreement": None, "weight": None} for name in LEVELS},
        "confusion": {
            "row_labels": LEVELS_WITH_NONE,
            "column_labels": LEVELS,
            "rows": "review label",
            "columns": "pre-label",
            "counts": [],
        },
    }


def _minimal_brief():
    """The smallest brief that passes the format rules, built from docs/brief.schema.json."""
    three = {"0": 0, "1": 0, "2": 0}
    three_shares = {"0": None, "1": None, "2": None}
    return {
        "format_version": "2.2",
        "generated_at": "2026-01-31T12:00:00Z",
        "scope": {"source": "hf://example", "granularity": "batch", "tickers": "all", "n_classes": 3},
        "dataset": {
            "name": "d",
            "revision": "r",
            "file": "f",
            "license": "MIT",
            "citation": "c",
            "label_meaning": {"0": "bearish", "1": "neutral", "2": "bullish"},
            "label_from_sentiment": {"0": 1, "1": 2, "2": 0},
            "sentiment_counts": dict(three),
            "n_posts": 0,
            "n_unique_post_ids": 0,
            "n_empty_text": 0,
            "class_counts": dict(three),
            "class_shares": dict(three_shares),
            "length_words": {"mean": None, "median": None, "p90": None, "p99": None, "min": None, "max": None},
            "ticker_mentions": {
                "rule": "r",
                "n_posts": 0,
                "share": None,
                "by_class": dict(three),
                "share_within_class": dict(three_shares),
            },
            "duplicates": {"n_rows_repeating_an_earlier_text": 0, "n_distinct_texts_repeated": 0},
            "n_posts_with_links": 0,
            "sample": {
                "n_classes": 3,
                "ticker_only": False,
                "seed": 0,
                "per_class_requested": 1,
                "available_by_class": {"0": 0, "2": 0},
                "per_class": 0,
                "class_counts": {"0": 0, "2": 0},
                "n_posts": 0,
                "n_has_ticker": 0,
            },
            "cleaning": {
                "emoji_to_words": False,
                "keep_negations": False,
                "steps": ["to_lowercase"],
                "avg_words_before": None,
                "avg_words_after": None,
                "n_empty_after": 0,
                "clean_texts_matches_steps": True,
                "examples": [],
            },
        },
        "sentiment": {
            "tokenization": {
                "used_by_models": False,
                "text": "t",
                "n_posts": 0,
                "nltk_word_tokenize": {"vocab_size": 0, "avg_tokens_per_post": None},
                "bpe": {
                    "vocab_size": 0,
                    "vocab_size_requested": 1,
                    "n_special_tokens": 0,
                    "n_single_characters": 0,
                    "n_merged_pieces": 0,
                    "trained_on": "t",
                    "avg_tokens_per_post": None,
                },
                "examples": [],
            },
            "classes": ["0", "1", "2"],
            "split": _sentiment_split(),
            "vectorizers": _vectorizers(),
            "models": ["count_network"],
            "training": {
                "epochs": 1,
                "batch_size": 1,
                "optimizer": "adam",
                "seed": 0,
                "output_layer": "o",
                "loss": "l",
                "target_of_label": {"0": 0, "2": 1},
                "history": {},
            },
            "selection": {"by": "b", "validation_macro_f1": {}, "selected": "count_network"},
            "scoring": {
                "function": "sentiment_proba",
                "input": "i",
                "output": "o",
                "column_labels": ["0", "1", "2"],
                "bullish_column": 2,
                "model": "count_network",
                "train_ids": "t",
                "n_train_ids": 0,
                "check": {"n_texts": 0, "n_columns": 0, "rows_sum_to_one": True,
                          "matches_evaluated_predictions": True},
                "score_texts": {
                    "function": "score_texts",
                    "input": "i",
                    "columns": ["a", "b", "c"],
                    "demo": {"n_texts": 0, "n_rows": 0, "rows_sum_to_one": True, "call_is_highest": True},
                },
            },
            "test_texts_also_in_train": {"same_text": 0, "same_clean_text": 0},
            "evaluation": {
                "subsets": {"all_test": "a", "test_has_ticker": "b"},
                "baselines": [],
                "majority_label": "0",
                "rows": [],
            },
            "beats_baselines": {},
            "confusion_matrices": {},
        },
        "levels": {
            "silver_labels": "s",
            "labels_source": "s",
            "labels_file": {
                "sha256": "a" * 64,
                "n_rows": 0,
                "label_counts": {name: 0 for name in LEVELS_WITH_NONE + ["disputed", "unparsed"]},
                "models": [],
                "prompt_versions": [],
            },
            "matching": {"data_is_sample": False, "n_matched": 0, "n_not_in_data": 0, "n_other_text": 0},
            "dropped": {"disputed": 0, "unparsed": 0},
            "classes": LEVELS_WITH_NONE,
            "balance": {
                "enabled": False,
                "seed": 0,
                "counts_before": {name: 0 for name in LEVELS_WITH_NONE},
                "counts_after": {name: 0 for name in LEVELS_WITH_NONE},
            },
            "split": _levels_split(),
            "vectorizers": _vectorizers(),
            "models": ["count_network"],
            "training": {
                "epochs": 1,
                "batch_size": 1,
                "optimizer": "adam",
                "seed": 0,
                "output_layer": "o",
                "loss": "l",
                "target_of_label": {name: 0 for name in LEVELS_WITH_NONE},
                "history": {},
            },
            "selection": {"by": "b", "validation_macro_f1": {}, "selected": "count_network"},
            "evaluation": {"subsets": {"all_test": "a"}, "baselines": [], "majority_label": "none", "rows": []},
            "confusion_matrices": {},
            "beats_baselines": {},
            "groups": {
                "mapping": {
                    "assets_dividends": "numbers",
                    "earnings": "numbers",
                    "revenue_business": "numbers",
                    "price_chart": "chart_story",
                    "story_macro": "chart_story",
                    "emotion_only": "emotion",
                },
                "n_true_none": 0,
                "n_called_none": {},
                "evaluation": {"classes": ["numbers", "chart_story", "emotion"], "rows": []},
                "confusion_matrices": {},
            },
            "review": {"human": _level_review(), "second_model": _level_review()},
        },
        "replay": {
            "source": {
                "dataset": "d",
                "revision": "r",
                "license": "MIT",
                "file": "f",
                "sha256": "a" * 64,
                "n_rows": 0,
            },
            "ticker": "NVDA",
            "start": "2026-01-01",
            "end": "2026-01-31",
            "bucket": "M",
            "min_bucket_posts": 1,
            "n_posts": 0,
            "n_none": 0,
            "buckets": [],
            "monthly_by_ticker": [],
        },
    }


def _check_new_brief():
    empty = brief.new_brief("hf://example", ticker_only=False, n_classes=3)
    _check(empty["format_version"] == brief.FORMAT_VERSION, "new_brief sets format_version")
    _check(empty["generated_at"] is None, "new_brief leaves generated_at None")
    for section in ("dataset", "sentiment", "levels", "replay"):
        _check(empty[section] is None, f"new_brief leaves {section} None")
    scope = empty["scope"]
    _check(scope["source"] == "hf://example", "new_brief copies source into scope")
    _check(scope["granularity"] == "batch", "new_brief sets granularity to batch")
    _check(scope["tickers"] == "all", "new_brief defaults tickers to all")
    _check(scope["n_classes"] == 3, "new_brief defaults n_classes to 3")
    _check(brief.new_brief("hf://example", ticker_only=True)["scope"]["tickers"] == "has_ticker_only",
           "new_brief sets tickers to has_ticker_only")
    _check(brief.new_brief("hf://example", n_classes=2)["scope"]["n_classes"] == 2,
           "new_brief honours n_classes")


def _check_field_path():
    _check(brief.field_path(()) == "brief", "field_path maps the top level to brief")
    _check(brief.field_path(("sentiment",)) == "sentiment", "field_path maps a single name")
    _check(brief.field_path(("sentiment", "evaluation", "rows", 0)) == "sentiment.evaluation.rows[0]",
           "field_path joins names and list indexes")


def _check_non_finite_numbers():
    document = {
        "nan": float("nan"),
        "list": [float("inf"), float("-inf")],
        "nested": {"np_nan": np.float64("nan")},
    }
    found = brief.non_finite_numbers(document)
    paths = {tuple(parts) for parts, _ in found}
    expected = {("nan",), ("list", 0), ("list", 1), ("nested", "np_nan")}
    _check(paths == expected, "non_finite_numbers reports the right paths")
    _check(all(not math.isfinite(number) for _, number in found), "non_finite_numbers reports non-finite numbers")
    _check(len(found) == 4, "non_finite_numbers finds every non-finite number")
    finite = {"a": 1, "b": [2.5, np.float64(3.5)], "c": {"d": 0}}
    _check(brief.non_finite_numbers(finite) == [], "non_finite_numbers finds nothing in a finite document")


def _check_to_json_safe():
    converted = brief.to_json_safe({
        1: np.int64(5),
        "f": np.float64(1.5),
        "b": np.bool_(True),
        "t": (1, 2),
        "na": pd.NA,
        "nan": float("nan"),
        "inf": np.float64("inf"),
        "plain": True,
    })
    _check(converted["1"] == 5 and isinstance(converted["1"], int), "to_json_safe turns numpy integers into int")
    _check(converted["f"] == 1.5 and isinstance(converted["f"], float), "to_json_safe turns numpy floats into float")
    _check(converted["b"] is True, "to_json_safe turns numpy booleans into bool")
    _check(converted["t"] == [1, 2] and isinstance(converted["t"], list), "to_json_safe turns tuples into lists")
    _check(converted["na"] is None, "to_json_safe turns pd.NA into None")
    _check(converted["nan"] is None, "to_json_safe turns NaN into None")
    _check(converted["inf"] is None, "to_json_safe turns infinity into None")
    _check(converted["plain"] is True, "to_json_safe keeps plain booleans")
    _check("1" in converted and 1 not in converted, "to_json_safe turns non-string keys into strings")


def _check_problems_and_validate():
    passing = _minimal_brief()
    _check(brief.brief_problems(passing) == [], "brief_problems returns an empty list for a passing brief")
    try:
        brief.validate_brief(passing)
        _check(True, "validate_brief raises nothing for a passing brief")
    except ValueError:
        _check(False, "validate_brief raises nothing for a passing brief")

    broken = _minimal_brief()
    broken["extra_field"] = 1
    problems = brief.brief_problems(broken)
    _check(len(problems) >= 1, "brief_problems lists at least one problem for a breaking brief")
    _check(any("extra_field" in line for line in problems), "a problem line names the offending field")
    try:
        brief.validate_brief(broken)
        _check(False, "validate_brief raises ValueError for a breaking brief")
        message = ""
    except ValueError as exc:
        _check(True, "validate_brief raises ValueError for a breaking brief")
        message = str(exc)
    _check("1 place" in message, "validate_brief states the number of problems")


def _check_save_brief():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        broken = _minimal_brief()
        broken["generated_at"] = None
        broken["extra_field"] = 1
        broken_target = tmp_path / "broken.json"
        try:
            brief.save_brief(broken, broken_target)
        except ValueError:
            pass
        _check(not broken_target.exists(), "save_brief writes nothing for a breaking brief")

        passing = _minimal_brief()
        passing["generated_at"] = None
        passing_target = tmp_path / "passing.json"
        written = brief.save_brief(passing, passing_target)
        _check(passing_target.exists(), "save_brief writes the file for a passing brief")
        text = passing_target.read_text(encoding="utf-8")
        _check(text.endswith("\n"), "save_brief ends the file with a newline")
        _check(json.loads(text) == written, "save_brief writes valid JSON equal to what it returns")
        stamped = json.loads(text)["generated_at"]
        _check(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", stamped) is not None,
               "save_brief stamps generated_at as YYYY-MM-DDTHH:MM:SSZ")


def main():
    _check_new_brief()
    _check_field_path()
    _check_non_finite_numbers()
    _check_to_json_safe()
    _check_problems_and_validate()
    _check_save_brief()
    print(f"brief self-test: {_CHECKS} checks passed")


if __name__ == "__main__":
    main()
