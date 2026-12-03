import csv
import re
from pathlib import Path
from rapidfuzz import fuzz

UNIT_ALIASES = {
    "milligram": "mg",
    "milligrams": "mg",
    "mgs": "mg",
    "microgram": "mcg",
    "micrograms": "mcg",
    "ug": "mcg",
    "µg": "mcg",
    "gram": "g",
    "grams": "g",
    "gm": "g",
    "ml": "ml",
    "iu": "iu",
}


def load_medicines(csv_path: str | Path) -> list[dict[str, str]]:
    """Load verified medicine rows from a CSV file."""
    with open(csv_path, mode="r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize_name(text: str) -> str:
    """Normalize medicine brand/generic name for comparison."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_strength_tokens(text: str) -> tuple[str, ...]:
    """Extract sorted normalized (number+unit) tokens from a strength string."""
    if not text:
        return ()
    lowered = text.lower().strip()
    if lowered in {"standard", "n/a", "na", "none"}:
        return ()

    matches = re.findall(r"(\d+(?:\.\d+)?)\s*([a-zµ]+)?", lowered)
    tokens: list[str] = []
    for num_str, unit in matches:
        num = num_str.rstrip("0").rstrip(".") if "." in num_str else num_str
        norm_unit = UNIT_ALIASES.get(unit, unit) if unit else ""
        tokens.append(f"{num}{norm_unit}")
    return tuple(sorted(tokens))


def strengths_compatible(extracted: str, expected: str) -> tuple[bool, str]:
    """
    Ensure strength matches safely so e.g. Dolo 500 never matches Dolo 650.
    Returns (is_ok, reason).
    """
    expected_tokens = extract_strength_tokens(expected)
    if not expected_tokens:
        return True, "no numeric strength required"

    extracted_tokens = extract_strength_tokens(extracted)
    if not extracted_tokens:
        return False, "strength missing from scan"

    if extracted_tokens == expected_tokens:
        return True, "exact strength match"

    # Allow unit-less number match ONLY if the CSV has a single numeric value
    # and the extracted side omitted the unit (e.g. "Dolo 650" -> strength="650").
    ext_nums = tuple(re.sub(r"[a-zµ]+$", "", t) for t in extracted_tokens)
    exp_nums = tuple(re.sub(r"[a-zµ]+$", "", t) for t in expected_tokens)
    ext_has_units = any(re.search(r"[a-zµ]+$", t) for t in extracted_tokens)
    if not ext_has_units and ext_nums == exp_nums:
        return True, "numeric strength match (unit omitted on label)"

    return False, f"strength mismatch (read '{extracted}', expected '{expected}')"


def match_medicine(
    extracted_name: str,
    extracted_strength: str,
    medicines: list[dict[str, str]],
    score_cutoff: float = 72.0,
) -> dict | None:
    """
    Fuzzy-match medicine_name against verified CSV rows and enforce strength agreement.
    Returns a dict with 'row', 'score', and 'strength_note', or None if unsafe/unmatched.
    """
    query_name = normalize_name(extracted_name)
    if not query_name:
        return None

    # Include extracted strength in a combined query in case the brand has numbers
    # like "Dolo 650" or "Augmentin 625 Duo" that were split across fields.
    combined_query = normalize_name(f"{extracted_name} {extracted_strength}")

    scored: list[tuple[float, dict[str, str]]] = []
    for row in medicines:
        row_name = normalize_name(row["name"])
        score_direct = fuzz.WRatio(query_name, row_name)
        score_combined = fuzz.token_sort_ratio(combined_query, row_name)
        best_score = max(score_direct, score_combined)
        if best_score >= score_cutoff:
            scored.append((best_score, row))

    if not scored:
        return None

    scored.sort(key=lambda item: item[0], reverse=True)

    # Check top candidates whose name scores match well; require strength compatibility.
    for score, row in scored:
        ok, reason = strengths_compatible(extracted_strength, row["strength"])
        if ok:
            return {
                "row": row,
                "score": round(float(score), 1),
                "strength_note": reason,
            }

    return None
