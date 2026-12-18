"""Unit tests for scripts/domain_features.py."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.domain_features import (  # noqa: E402
    FEATURE_NAMES,
    build_domain_features,
    extract_domain_features,
)


def test_constraint_unicode_ineq_and_power_of_10() -> None:
    feat = extract_domain_features(
        "Array Sum",
        "Given an array of length n (1 ≤ n ≤ 10^5), compute the sum.",
        "[]",
    )
    assert feat["f_max_exp10"] == 5.0
    assert feat["f_n_le_20"] == 0.0
    assert feat["f_n_le_1e3"] == 0.0
    assert feat["f_n_le_1e5"] == 1.0
    assert feat["f_n_ge_1e9"] == 0.0
    assert feat["f_num_constraint_ineq"] == 2.0


def test_constraint_multiplier_2_times_10_pow_5() -> None:
    feat = extract_domain_features(
        "Queries on Tree",
        "Constraints: n <= 2*10^5 and q <= 10^5. Answer each query on the tree.",
        "[]",
    )
    assert feat["f_max_exp10"] == 5.0
    # 2 * 10^5 = 200,000 > 1e5, so f_n_le_1e5 is 0 and f_n_ge_1e9 is 0.
    assert feat["f_n_le_1e5"] == 0.0
    assert feat["f_n_ge_1e9"] == 0.0
    assert feat["f_kw_tree"] == 1.0
    assert feat["f_kw_query"] == 1.0
    assert feat["f_num_constraint_ineq"] == 2.0


def test_modulo_1e9_plus_7_variants() -> None:
    for text in (
        "Print the answer modulo 10^9 + 7.",
        "Return the count mod 1000000007.",
        "Output value modulo 10^9+7.",
        "Compute result modulo 1e9+7.",
    ):
        feat = extract_domain_features("Mod Problem", text, "[]")
        assert feat["f_has_mod_1e9_7"] == 1.0
        assert feat["f_has_mod_998244353"] == 0.0
        assert feat["f_has_mod_any"] == 1.0


def test_modulo_998244353_and_small_mod_not_flagged() -> None:
    feat = extract_domain_features(
        "NTT Counting",
        "Find the number of ways modulo 998244353.",
        "[]",
    )
    assert feat["f_has_mod_998244353"] == 1.0
    assert feat["f_has_mod_1e9_7"] == 0.0
    assert feat["f_has_mod_any"] == 1.0

    small_mod = extract_domain_features(
        "Parity Check",
        "Check if x mod 2 = 0 for 1 <= n <= 20.",
        "[]",
    )
    assert small_mod["f_has_mod_1e9_7"] == 0.0
    assert small_mod["f_has_mod_998244353"] == 0.0
    assert small_mod["f_has_mod_any"] == 0.0
    assert small_mod["f_n_le_20"] == 1.0
    assert small_mod["f_n_le_1e3"] == 1.0
    assert small_mod["f_n_le_1e5"] == 1.0


def test_empty_string_inputs() -> None:
    feat = extract_domain_features("", "", "")
    assert list(feat.keys()) == FEATURE_NAMES
    assert all(v == 0.0 for v in feat.values())


def test_none_and_nan_inputs_never_crash() -> None:
    feat_none = extract_domain_features(None, None, None)
    feat_nan = extract_domain_features(np.nan, float("nan"), pd.NA)  # type: ignore[arg-type]
    assert list(feat_none.keys()) == FEATURE_NAMES
    assert list(feat_nan.keys()) == FEATURE_NAMES
    assert all(v == 0.0 for v in feat_none.values())
    assert all(v == 0.0 for v in feat_nan.values())


def test_invalid_json_sample_io() -> None:
    feat = extract_domain_features(
        "Broken JSON",
        "Given 1 <= n <= 1000, print the answer.",
        "{not valid json: [1, 2",
    )
    assert feat["f_sample_count"] == 0.0
    assert feat["f_sample_in_lines_max"] == 0.0
    assert feat["f_sample_out_lines_max"] == 0.0
    assert feat["f_sample_max_number_log10"] == 0.0
    assert feat["f_out_is_yesno"] == 0.0
    assert feat["f_out_is_int"] == 0.0
    assert feat["f_out_is_float"] == 0.0
    assert feat["f_out_is_multiline"] == 0.0
    assert feat["f_n_le_1e3"] == 1.0


def test_yesno_sample_io_single_and_multiline() -> None:
    sample_single = json.dumps([
        {"input": "3\n1 2 3\n", "output": "YES\n"},
        {"input": "2\n10 20\n", "output": "No\n"},
    ])
    feat_single = extract_domain_features("YesNo", "Decide if valid.", sample_single)
    assert feat_single["f_sample_count"] == 2.0
    assert feat_single["f_sample_in_lines_max"] == 2.0
    assert feat_single["f_sample_out_lines_max"] == 1.0
    assert feat_single["f_out_is_yesno"] == 1.0
    assert feat_single["f_out_is_int"] == 0.0
    assert feat_single["f_out_is_float"] == 0.0
    assert feat_single["f_out_is_multiline"] == 0.0

    sample_multi = json.dumps([
        {"input": "2\n1\n2\n", "output": "YES\nNO\n"},
    ])
    feat_multi = extract_domain_features("MultiYesNo", "Multiple test cases.", sample_multi)
    assert feat_multi["f_out_is_yesno"] == 1.0
    assert feat_multi["f_out_is_multiline"] == 1.0
    assert feat_multi["f_sample_out_lines_max"] == 2.0


def test_sample_io_two_lists_and_numeric_types() -> None:
    sample_int = json.dumps({"inputs": ["1 1000\n", "5 100000\n"], "outputs": ["42\n", "-7\n"]})
    feat_int = extract_domain_features("IntOut", "Return integer.", sample_int)
    assert feat_int["f_sample_count"] == 2.0
    assert feat_int["f_out_is_int"] == 1.0
    assert feat_int["f_out_is_float"] == 0.0
    assert feat_int["f_out_is_yesno"] == 0.0
    assert math.isclose(feat_int["f_sample_max_number_log10"], 5.0, rel_tol=1e-6)

    sample_float = json.dumps([{"input": "1 2", "output": "0.500000\n"}])
    feat_float = extract_domain_features("FloatOut", "Expected value.", sample_float)
    assert feat_float["f_out_is_float"] == 1.0
    assert feat_float["f_out_is_int"] == 0.0
    assert feat_float["f_kw_expected"] == 1.0


def test_exponent_forms_and_large_n_and_negative_exp_ignored() -> None:
    text = (
        "Precision 10^{-6} or 1e-9. Constraints: 1 <= n <= 10^9, "
        "value <= 200 000, mask < 2^20, also 10**4 and 10⁵ and 1e6."
    )
    feat = extract_domain_features("Big Powers", text, "[]")
    assert feat["f_max_exp10"] == 9.0
    assert feat["f_max_exp2"] == 20.0
    assert feat["f_n_ge_1e9"] == 1.0
    assert feat["f_n_le_1e5"] == 0.0

    neg_only = extract_domain_features("Tolerance", "Error within 10^-6 or 1e-9.", "[]")
    assert neg_only["f_max_exp10"] == 0.0


def test_keywords_whole_word_and_math_and_length() -> None:
    feat = extract_domain_features(
        "Convex Polygon Path",
        "Find a path in a graph. Compute a + b * c = sum modulo m.",
        "[]",
    )
    assert feat["f_kw_graph"] == 1.0
    assert feat["f_kw_geometry"] == 1.0
    assert feat["f_kw_tree"] == 0.0
    assert feat["f_kw_interactive"] == 0.0
    assert feat["f_math_symbol_count"] >= 5.0
    assert feat["f_len_title_words"] == 3.0
    assert feat["f_len_words"] == 16.0
    assert feat["f_len_sentences"] == 2.0
    assert feat["f_len_chars"] == float(len("Find a path in a graph. Compute a + b * c = sum modulo m."))

    # Substring false-positive guard: "street" != "tree", "empathy" != "path"
    sub = extract_domain_features("Street Empathy", "Walk down the street with empathy.", "[]")
    assert sub["f_kw_tree"] == 0.0
    assert sub["f_kw_graph"] == 0.0


def test_build_domain_features_preserves_index_order_and_ignores_targets() -> None:
    df = pd.DataFrame(
        {
            "title": ["First", "Second"],
            "description": ["1 <= n <= 10^5", "Modulo 998244353 with probability 1/2."],
            "sample_io": ['[{"input": "1", "output": "1"}]', "[]"],
            "problem_class": ["easy", "very_hard"],
            "problem_score": [0, 4],
        },
        index=[101, 42],
    )
    out = build_domain_features(df)
    assert list(out.columns) == FEATURE_NAMES
    assert list(out.index) == [101, 42]
    assert out.shape == (2, len(FEATURE_NAMES))
    assert not out.isna().any().any()
    assert out.loc[101, "f_max_exp10"] == 5.0
    assert out.loc[42, "f_has_mod_998244353"] == 1.0
    assert out.loc[42, "f_kw_probability"] == 1.0
    assert "problem_class" not in out.columns
    assert "problem_score" not in out.columns


if __name__ == "__main__":
    test_fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in test_fns:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(test_fns)} tests passed.")
