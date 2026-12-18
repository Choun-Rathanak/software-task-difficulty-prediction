"""Hand-crafted domain features for competitive programming problem statements."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data/processed"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data/features/domain"

# Editable keyword lists (matched case-insensitively as whole words/phrases).
KEYWORD_LISTS: dict[str, list[str]] = {
    "f_kw_graph": ["graph", "vertex", "vertices", "edge", "edges", "node", "nodes", "path"],
    "f_kw_tree": ["tree", "root", "subtree", "leaf", "ancestor"],
    "f_kw_query": ["query", "queries"],
    "f_kw_probability": ["probability", "probabilities", "random"],
    "f_kw_expected": ["expected value", "expectation"],
    "f_kw_interactive": ["interactive", "flush", "interaction"],
    "f_kw_geometry": ["polygon", "circle", "point", "points", "coordinates", "convex", "angle"],
}

FEATURE_NAMES: list[str] = [
    # Constraint size
    "f_max_exp10",
    "f_max_exp2",
    "f_n_le_20",
    "f_n_le_1e3",
    "f_n_le_1e5",
    "f_n_ge_1e9",
    "f_num_constraint_ineq",
    # Modulo
    "f_has_mod_1e9_7",
    "f_has_mod_998244353",
    "f_has_mod_any",
    # Keywords
    *KEYWORD_LISTS.keys(),
    # Math symbols
    "f_math_symbol_count",
    # Length
    "f_len_chars",
    "f_len_words",
    "f_len_sentences",
    "f_len_title_words",
    # sample_io
    "f_sample_count",
    "f_sample_in_lines_max",
    "f_sample_out_lines_max",
    "f_sample_max_number_log10",
    "f_out_is_yesno",
    "f_out_is_int",
    "f_out_is_float",
    "f_out_is_multiline",
]

FLAG_FEATURES: list[str] = [
    "f_n_le_20",
    "f_n_le_1e3",
    "f_n_le_1e5",
    "f_n_ge_1e9",
    "f_has_mod_1e9_7",
    "f_has_mod_998244353",
    "f_has_mod_any",
    *KEYWORD_LISTS.keys(),
    "f_out_is_yesno",
    "f_out_is_int",
    "f_out_is_float",
    "f_out_is_multiline",
]

_SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")

# --- Compiled regex patterns (compiled once at module load) ---

# Powers of 10: 10^k, 10^{k}, 10**k, 10⁵ (ignores negative exponents like 10^-6)
_EXP10_POW_RE = re.compile(
    r"(?<!\d)10\s*(?:\^|\*\*)\s*(?:\{\s*\+?(\d{1,6})\s*\}|\+?(\d{1,6})(?!\d|\.\d))"
)
_EXP10_SUP_RE = re.compile(r"(?<!\d)10([⁰¹²³⁴⁵⁶⁷⁸⁹]{1,6})")
_SCI_NOTATION_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)[eE]\+?(\d{1,4})(?!\w)")
_GROUPED_NUM_RE = re.compile(r"(?<!\d)([1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{0,2}(?: \d{3})+)(?!\d)")
_PLAIN_BIG_INT_RE = re.compile(r"(?<!\d)(?<!\d\.)([1-9]\d{3,})(?!\d|\.\d)")

# Powers of 2: 2^k, 2^{k}, 2**k, 2³⁰ (ignores negative exponents)
_EXP2_POW_RE = re.compile(
    r"(?<!\d)2\s*(?:\^|\*\*)\s*(?:\{\s*\+?(\d{1,6})\s*\}|\+?(\d{1,6})(?!\d|\.\d))"
)
_EXP2_SUP_RE = re.compile(r"(?<!\d)2([⁰¹²³⁴⁵⁶⁷⁸⁹]{1,6})")

# Numeric bound expression used on the upper-bound side of inequalities
_NUM_EXPR_PAT = (
    r"(?:"
    r"(?:\d+(?:\.\d+)?\s*(?:\*|×|·|x)\s*)?10\s*(?:\^|\*\*)\s*(?:\{\s*\+?\d{1,6}\s*\}|\+?\d{1,6})"
    r"|(?:\d+(?:\.\d+)?\s*(?:\*|×|·|x)\s*)?10[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,6}"
    r"|(?:\d+(?:\.\d+)?\s*(?:\*|×|·|x)\s*)?2\s*(?:\^|\*\*)\s*(?:\{\s*\+?\d{1,6}\s*\}|\+?\d{1,6})(?:\s*[+-]\s*\d+)?"
    r"|(?:\d+(?:\.\d+)?\s*(?:\*|×|·|x)\s*)?2[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,6}(?:\s*[+-]\s*\d+)?"
    r"|\d+(?:\.\d+)?[eE]\+?\d{1,4}"
    r"|[1-9]\d{0,2}(?:,\d{3})+"
    r"|[1-9]\d{0,2}(?: \d{3})+"
    r"|\d+"
    r")"
)

# Variable expression on the left of <= / < (or right of >= / >)
_VAR_EXPR_PAT = (
    r"(?:"
    r"\|[A-Za-z_][A-Za-z0-9_]*\|"
    r"|len\s*\([^)]{1,30}\)"
    r"|[A-Za-z_][A-Za-z0-9_.\[\]]{0,25}(?:\s*,\s*[A-Za-z_][A-Za-z0-9_.\[\]]{0,25}){0,5}"
    r")"
)

_UPPER_BOUND_LTR_RE = re.compile(
    rf"({_VAR_EXPR_PAT})\s*(<=|≤|<)\s*({_NUM_EXPR_PAT})(?!\d|\.\d)",
    re.IGNORECASE,
)
_UPPER_BOUND_RTL_RE = re.compile(
    rf"(?<!\d)(?<!\d\.)({_NUM_EXPR_PAT})\s*(>=|≥|>)\s*({_VAR_EXPR_PAT})",
    re.IGNORECASE,
)

# Detect whether a variable list/expression refers to N, n, or array/string length
_N_LIKE_VAR_RE = re.compile(
    r"(?:"
    r"(?:^|[\s,(|])n(?:$|[\s,)|])"
    r"|\|[a-zA-Z]\w*\|"
    r"|\blen\s*\("
    r"|\.length\b"
    r"|\blength\b"
    r")",
    re.IGNORECASE,
)

# Sub-parsers for a single matched numeric bound expression
_PARSE_POW_RE = re.compile(
    r"^(?:(?P<coef>\d+(?:\.\d+)?)\s*(?:\*|×|·|x)\s*)?"
    r"(?P<base>10|2)\s*(?:\^|\*\*)\s*\{?\s*\+?(?P<exp>\d{1,6})\s*\}?"
    r"(?:\s*(?P<sign>[+-])\s*(?P<offset>\d+))?$",
    re.IGNORECASE,
)
_PARSE_SUP_RE = re.compile(
    r"^(?:(?P<coef>\d+(?:\.\d+)?)\s*(?:\*|×|·|x)\s*)?"
    r"(?P<base>10|2)(?P<sup_exp>[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,6})"
    r"(?:\s*(?P<sign>[+-])\s*(?P<offset>\d+))?$",
    re.IGNORECASE,
)
_PARSE_SCI_RE = re.compile(r"^(?P<mant>\d+(?:\.\d+)?)[eE]\+?(?P<exp>\d{1,4})$")

# Inequality tokens (<=, >=, ≤, ≥, <, >) while excluding arrows like -> or <>
_INEQ_RE = re.compile(r"<=|>=|≤|≥|(?<!-)<(?!>)|(?<!-)>")

# Modulo patterns
_MOD_1E9_7_RE = re.compile(
    r"(?:"
    r"(?<!\d)10\s*(?:\^|\*\*)\s*\{?\s*9\s*\}?\s*\+\s*7(?!\d)"
    r"|(?<!\d)10⁹\s*\+\s*7(?!\d)"
    r"|(?<!\d)1e9\s*\+\s*7(?!\d)"
    r"|(?<!\d)1000000007(?!\d)"
    r"|(?<!\d)1[,\s]000[,\s]000[,\s]007(?!\d)"
    r"|\bmod(?:ulo)?\s*\(?\s*109\s*\+\s*7\b"
    r")",
    re.IGNORECASE,
)
_MOD_998244353_RE = re.compile(r"(?<!\d)998[,\s]?244[,\s]?353(?!\d)")
_MOD_WORD_RE = re.compile(r"\bmod(?:ulo)?\b", re.IGNORECASE)
_LARGE_NUM_IN_MOD_RE = re.compile(
    r"(?:"
    r"10\s*(?:\^|\*\*)\s*\{?\s*\+?[3-9]\d*\s*\}?"
    r"|10[³⁴⁵⁶⁷⁸⁹][⁰¹²³⁴⁵⁶⁷⁸⁹]*"
    r"|2\s*(?:\^|\*\*)\s*\{?\s*\+?(?:[1-9]\d+)\s*\}?"
    r"|\d+(?:\.\d+)?[eE]\+?[3-9]\d*"
    r"|[1-9]\d{0,2}(?:,\d{3})+"
    r"|[1-9]\d{0,2}(?: \d{3})+"
    r"|\b[1-9]\d{3,}\b"
    r"|\b\d{2,}\s*\^\s*[2-9]\b"
    r")",
    re.IGNORECASE,
)

# Whole-word, case-insensitive keyword regexes compiled from KEYWORD_LISTS
_KEYWORD_RES: dict[str, re.Pattern[str]] = {
    feat_name: re.compile(
        r"\b(?:" + "|".join(re.escape(term).replace(r"\ ", r"\s+") for term in terms) + r")\b",
        re.IGNORECASE,
    )
    for feat_name, terms in KEYWORD_LISTS.items()
}

# Math symbols and words
_MATH_SYMBOL_RE = re.compile(
    r"<=|>=|[≤≥<>=+\-*/^%∑∏]|\b(?:sum|modulo)\b",
    re.IGNORECASE,
)

# Sentence splitting (avoids splitting decimal numbers such as 0.5)
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)[.!?]+(?:\s+|$)|(?<=\d)[.!?]+(?=\s+[A-Z]|\s*$)")

# sample_io output helpers
_YESNO_LINE_RE = re.compile(r"^(?:yes|no)$", re.IGNORECASE)
_SINGLE_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_TOKEN_RE = re.compile(r"(?<![\d.])[+-]?\d+\.\d+(?![\d.])")
_SAMPLE_INT_RE = re.compile(r"(?<!\d)(?<!\d\.)(\d+)(?!\d|\.\d)")


def _to_clean_str(value: Any) -> str:
    """Safely convert any input (including None or NaN) to a string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _safe_log10_digits(digits: str) -> float:
    """Compute log10 of a non-negative integer digit string without float overflow."""
    stripped = digits.lstrip("0")
    if not stripped:
        return 0.0
    if len(stripped) <= 15:
        val = int(stripped)
        return math.log10(val) if val >= 1 else 0.0
    lead = float(stripped[:15])
    return (len(stripped) - 15) + math.log10(lead)


def _parse_bound_value(expr: str) -> float | None:
    """Parse a numeric constraint expression into a float (capped at 1e300)."""
    s = expr.strip()
    if not s:
        return None

    m = _PARSE_POW_RE.match(s)
    if m:
        coef = float(m.group("coef")) if m.group("coef") else 1.0
        base = int(m.group("base"))
        exp = int(m.group("exp"))
        log_val = math.log10(coef) + exp * math.log10(base) if coef > 0 else -1.0
        if log_val > 300:
            return 1e300
        val = coef * (base**exp)
        if m.group("offset"):
            offset = int(m.group("offset"))
            val = val + offset if m.group("sign") == "+" else val - offset
        return float(val)

    m = _PARSE_SUP_RE.match(s)
    if m:
        coef = float(m.group("coef")) if m.group("coef") else 1.0
        base = int(m.group("base"))
        exp = int(m.group("sup_exp").translate(_SUPERSCRIPT_MAP))
        log_val = math.log10(coef) + exp * math.log10(base) if coef > 0 else -1.0
        if log_val > 300:
            return 1e300
        val = coef * (base**exp)
        if m.group("offset"):
            offset = int(m.group("offset"))
            val = val + offset if m.group("sign") == "+" else val - offset
        return float(val)

    m = _PARSE_SCI_RE.match(s)
    if m:
        mant = float(m.group("mant"))
        exp = int(m.group("exp"))
        if mant <= 0:
            return 0.0
        if math.log10(mant) + exp > 300:
            return 1e300
        return float(mant * (10.0**exp))

    digits = s.replace(",", "").replace(" ", "")
    if digits.isdigit():
        if len(digits) > 300:
            return 1e300
        return float(int(digits))
    return None


def _extract_max_exp10(text: str) -> float:
    """Return the largest base-10 exponent or log10 of large numbers in text."""
    max_exp = 0.0

    for m in _EXP10_POW_RE.finditer(text):
        k_str = m.group(1) or m.group(2)
        if k_str:
            k = float(int(k_str))
            if k > max_exp:
                max_exp = k

    for m in _EXP10_SUP_RE.finditer(text):
        k = float(int(m.group(1).translate(_SUPERSCRIPT_MAP)))
        if k > max_exp:
            max_exp = k

    for m in _SCI_NOTATION_RE.finditer(text):
        mant = float(m.group(1))
        exp = int(m.group(2))
        if mant > 0 and exp > 0:
            val = math.log10(mant) + exp
            if val > max_exp:
                max_exp = val

    for m in _GROUPED_NUM_RE.finditer(text):
        digits = m.group(1).replace(",", "").replace(" ", "")
        val = _safe_log10_digits(digits)
        if val > max_exp:
            max_exp = val

    for m in _PLAIN_BIG_INT_RE.finditer(text):
        val = _safe_log10_digits(m.group(1))
        if val > max_exp:
            max_exp = val

    return float(max_exp)


def _extract_max_exp2(text: str) -> float:
    """Return the largest k found in 2^k expressions (0.0 if none)."""
    max_exp = 0.0

    for m in _EXP2_POW_RE.finditer(text):
        k_str = m.group(1) or m.group(2)
        if k_str:
            k = float(int(k_str))
            if k > max_exp:
                max_exp = k

    for m in _EXP2_SUP_RE.finditer(text):
        k = float(int(m.group(1).translate(_SUPERSCRIPT_MAP)))
        if k > max_exp:
            max_exp = k

    return float(max_exp)


def _extract_n_upper_bound(text: str) -> float | None:
    """Extract the largest upper bound for N/n-like variables, falling back to any bound."""
    n_bounds: list[float] = []
    all_bounds: list[float] = []

    for m in _UPPER_BOUND_LTR_RE.finditer(text):
        var_part, op, num_part = m.group(1), m.group(2), m.group(3)
        val = _parse_bound_value(num_part)
        if val is None or val <= 0:
            continue
        if op == "<" and val > 1 and val < 1e15:
            val -= 1.0
        all_bounds.append(val)
        if _N_LIKE_VAR_RE.search(var_part):
            n_bounds.append(val)

    for m in _UPPER_BOUND_RTL_RE.finditer(text):
        num_part, op, var_part = m.group(1), m.group(2), m.group(3)
        val = _parse_bound_value(num_part)
        if val is None or val <= 0:
            continue
        if op == ">" and val > 1 and val < 1e15:
            val -= 1.0
        all_bounds.append(val)
        if _N_LIKE_VAR_RE.search(var_part):
            n_bounds.append(val)

    if n_bounds:
        return max(n_bounds)
    if all_bounds:
        return max(all_bounds)
    return None


def _has_mod_any(text: str, has_1e9_7: float, has_998: float) -> float:
    """Return 1.0 if modulo/mod appears together with a large number."""
    if has_1e9_7 > 0.0 or has_998 > 0.0:
        return 1.0
    for m in _MOD_WORD_RE.finditer(text):
        start = max(0, m.start() - 30)
        end = min(len(text), m.end() + 50)
        if _LARGE_NUM_IN_MOD_RE.search(text[start:end]):
            return 1.0
    return 0.0


def _count_sentences(text: str) -> float:
    """Count non-empty sentences in description text."""
    stripped = text.strip()
    if not stripped:
        return 0.0
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip()]
    return float(max(1, len(parts)))


def _parse_sample_io(sample_io: Any) -> list[tuple[str, str]]:
    """Parse sample_io JSON into a list of (input_str, output_str) pairs."""
    if sample_io is None:
        return []

    parsed: Any
    if isinstance(sample_io, (list, dict)):
        parsed = sample_io
    else:
        raw = _to_clean_str(sample_io).strip()
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            return []

    pairs: list[tuple[str, str]] = []
    if isinstance(parsed, list):
        if (
            len(parsed) == 2
            and isinstance(parsed[0], list)
            and isinstance(parsed[1], list)
            and len(parsed[0]) == len(parsed[1])
            and not any(isinstance(x, dict) for x in parsed[0])
        ):
            for inp, out in zip(parsed[0], parsed[1]):
                pairs.append((_to_clean_str(inp), _to_clean_str(out)))
            return pairs

        for item in parsed:
            if isinstance(item, dict):
                inp = item.get("input", item.get("in", ""))
                out = item.get("output", item.get("out", ""))
                pairs.append((_to_clean_str(inp), _to_clean_str(out)))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                pairs.append((_to_clean_str(item[0]), _to_clean_str(item[1])))
        return pairs

    if isinstance(parsed, dict):
        inputs = parsed.get("inputs", parsed.get("input"))
        outputs = parsed.get("outputs", parsed.get("output"))
        if isinstance(inputs, list) and isinstance(outputs, list):
            n = max(len(inputs), len(outputs))
            for i in range(n):
                inp = inputs[i] if i < len(inputs) else ""
                out = outputs[i] if i < len(outputs) else ""
                pairs.append((_to_clean_str(inp), _to_clean_str(out)))
        elif inputs is not None or outputs is not None:
            pairs.append((_to_clean_str(inputs), _to_clean_str(outputs)))
        return pairs

    return []


def _count_lines(text: str) -> int:
    """Count lines in a sample I/O string, ignoring trailing line breaks."""
    cleaned = text.strip("\r\n")
    if not cleaned:
        return 0
    return len(cleaned.splitlines())


def _extract_sample_features(sample_io: Any) -> dict[str, float]:
    """Extract structural and output-type features from sample_io."""
    pairs = _parse_sample_io(sample_io)
    if not pairs:
        return {
            "f_sample_count": 0.0,
            "f_sample_in_lines_max": 0.0,
            "f_sample_out_lines_max": 0.0,
            "f_sample_max_number_log10": 0.0,
            "f_out_is_yesno": 0.0,
            "f_out_is_int": 0.0,
            "f_out_is_float": 0.0,
            "f_out_is_multiline": 0.0,
        }

    in_lines_max = 0
    out_lines_max = 0
    max_num_log10 = 0.0
    outputs: list[str] = []

    for inp, out in pairs:
        in_lines_max = max(in_lines_max, _count_lines(inp))
        out_lines_max = max(out_lines_max, _count_lines(out))
        outputs.append(out)
        for text_blob in (inp, out):
            for m in _SAMPLE_INT_RE.finditer(text_blob):
                val = _safe_log10_digits(m.group(1))
                if val > max_num_log10:
                    max_num_log10 = val

    non_empty_outputs = [o.strip() for o in outputs if o.strip()]
    if non_empty_outputs:
        all_yesno = len(non_empty_outputs) == len(outputs) and all(
            all(_YESNO_LINE_RE.match(ln.strip()) for ln in o.splitlines() if ln.strip())
            for o in non_empty_outputs
        )
        all_int = len(non_empty_outputs) == len(outputs) and all(
            _SINGLE_INT_RE.match(o) is not None for o in non_empty_outputs
        )
        any_float = any(_FLOAT_TOKEN_RE.search(o) is not None for o in non_empty_outputs)
    else:
        all_yesno = False
        all_int = False
        any_float = False

    return {
        "f_sample_count": float(len(pairs)),
        "f_sample_in_lines_max": float(in_lines_max),
        "f_sample_out_lines_max": float(out_lines_max),
        "f_sample_max_number_log10": float(max_num_log10),
        "f_out_is_yesno": 1.0 if all_yesno else 0.0,
        "f_out_is_int": 1.0 if all_int else 0.0,
        "f_out_is_float": 1.0 if any_float else 0.0,
        "f_out_is_multiline": 1.0 if out_lines_max > 1 else 0.0,
    }


def extract_domain_features(
    title: str | None,
    description: str | None,
    sample_io: str | None,
) -> dict[str, float]:
    """Extract all hand-crafted domain features for one competitive programming problem."""
    clean_title = _to_clean_str(title)
    clean_desc = _to_clean_str(description)
    combined = f"{clean_title} {clean_desc}".strip()

    max_exp10 = _extract_max_exp10(combined)
    max_exp2 = _extract_max_exp2(combined)
    n_bound = _extract_n_upper_bound(combined)

    has_mod_1e9_7 = 1.0 if _MOD_1E9_7_RE.search(combined) else 0.0
    has_mod_998 = 1.0 if _MOD_998244353_RE.search(combined) else 0.0
    has_mod_any = _has_mod_any(combined, has_mod_1e9_7, has_mod_998)

    features: dict[str, float] = {
        "f_max_exp10": max_exp10,
        "f_max_exp2": max_exp2,
        "f_n_le_20": 1.0 if (n_bound is not None and n_bound <= 20.0) else 0.0,
        "f_n_le_1e3": 1.0 if (n_bound is not None and n_bound <= 1_000.0) else 0.0,
        "f_n_le_1e5": 1.0 if (n_bound is not None and n_bound <= 100_000.0) else 0.0,
        "f_n_ge_1e9": 1.0 if (n_bound is not None and n_bound >= 1_000_000_000.0) else 0.0,
        "f_num_constraint_ineq": float(len(_INEQ_RE.findall(combined))),
        "f_has_mod_1e9_7": has_mod_1e9_7,
        "f_has_mod_998244353": has_mod_998,
        "f_has_mod_any": has_mod_any,
    }

    for feat_name, pattern in _KEYWORD_RES.items():
        features[feat_name] = 1.0 if pattern.search(combined) else 0.0

    features["f_math_symbol_count"] = float(len(_MATH_SYMBOL_RE.findall(combined)))
    features["f_len_chars"] = float(len(clean_desc))
    features["f_len_words"] = float(len(clean_desc.split()))
    features["f_len_sentences"] = _count_sentences(clean_desc)
    features["f_len_title_words"] = float(len(clean_title.split()))

    features.update(_extract_sample_features(sample_io))
    return features


def build_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the domain feature matrix for a DataFrame while preserving index and order."""
    titles = df["title"].tolist() if "title" in df.columns else [None] * len(df)
    descriptions = df["description"].tolist() if "description" in df.columns else [None] * len(df)
    sample_ios = df["sample_io"].tolist() if "sample_io" in df.columns else [None] * len(df)

    records = [
        extract_domain_features(t, d, s)
        for t, d, s in zip(titles, descriptions, sample_ios)
    ]
    out_df = pd.DataFrame(records, index=df.index, columns=FEATURE_NAMES, dtype=float)
    return out_df


def summarize_domain_features(features_df: pd.DataFrame, split_name: str = "train") -> dict[str, Any]:
    """Compute coverage, flag means, and constant-flag diagnostics for a feature table."""
    n_rows, n_features = features_df.shape
    pct_exp10_pos = float((features_df["f_max_exp10"] > 0).mean() * 100.0) if n_rows else 0.0
    flag_means = {col: float(features_df[col].mean()) for col in FLAG_FEATURES}
    always_zero = [col for col, mean in flag_means.items() if mean == 0.0]
    always_one = [col for col, mean in flag_means.items() if mean == 1.0]
    return {
        "split": split_name,
        "num_rows": int(n_rows),
        "num_features": int(n_features),
        "pct_f_max_exp10_gt_0": pct_exp10_pos,
        "flag_means": flag_means,
        "always_zero_flags": always_zero,
        "always_one_flags": always_one,
    }


def run_extraction(splits_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Extract unscaled domain features for train/val/test splits and save to out_dir."""
    splits_dir = Path(splits_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_files = {
        "train": splits_dir / "taco_train.csv",
        "val": splits_dir / "taco_val.csv",
        "test": splits_dir / "taco_test.csv",
    }

    shapes: dict[str, list[int]] = {}
    saved_files: dict[str, str] = {}
    train_summary: dict[str, Any] = {}

    for split_name, csv_path in split_files.items():
        if not csv_path.exists():
            raise FileNotFoundError(f"Expected split CSV not found: {csv_path}")
        df = pd.read_csv(csv_path, low_memory=False)
        feat_df = build_domain_features(df)

        assert len(feat_df) == len(df), (
            f"{split_name} row count mismatch: {len(feat_df)} vs {len(df)}"
        )
        assert feat_df.index.equals(df.index), f"{split_name} index mismatch"
        assert not feat_df.isna().any().any(), f"{split_name} features contain NaN"

        out_csv = out_dir / f"X_{split_name}_domain.csv"
        feat_df.to_csv(out_csv, index=False)

        shapes[f"X_{split_name}_domain"] = [int(feat_df.shape[0]), int(feat_df.shape[1])]
        try:
            saved_files[f"X_{split_name}"] = str(out_csv.relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            saved_files[f"X_{split_name}"] = str(out_csv)

        if split_name == "train":
            train_summary = summarize_domain_features(feat_df, split_name="train")

    feature_names_path = out_dir / "feature_names.json"
    feature_names_path.write_text(json.dumps(FEATURE_NAMES, indent=2) + "\n", encoding="utf-8")

    metadata = {
        "experiment": "E7_domain_feature_extraction",
        "input_columns": ["title", "description", "sample_io"],
        "excluded_columns": ["problem_class", "problem_score"],
        "scaled": False,
        "num_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "shapes": shapes,
        "files": saved_files,
        "train_summary": train_summary,
    }
    metadata_path = out_dir / "domain_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _print_train_report(metadata: dict[str, Any]) -> None:
    """Print a concise diagnostic report of the extracted train features."""
    summary = metadata["train_summary"]
    print(f"Train rows        : {summary['num_rows']:,}")
    print(f"Number of features: {summary['num_features']}")
    print(f"f_max_exp10 > 0   : {summary['pct_f_max_exp10_gt_0']:.2f}%")
    print("\nFlag means (train):")
    for col, mean in summary["flag_means"].items():
        print(f"  {col:24s}: {mean:.4f} ({mean * 100:.2f}%)")
    print(
        "\nAlways-0 flags    :",
        ", ".join(summary["always_zero_flags"]) if summary["always_zero_flags"] else "None",
    )
    print(
        "Always-1 flags    :",
        ", ".join(summary["always_one_flags"]) if summary["always_one_flags"] else "None",
    )
    print("\nSaved shapes:", metadata["shapes"])


def main() -> None:
    """CLI entry point for building train/val/test domain feature CSVs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    metadata = run_extraction(args.splits_dir, args.out_dir)
    _print_train_report(metadata)


if __name__ == "__main__":
    main()
