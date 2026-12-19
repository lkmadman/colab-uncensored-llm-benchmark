# =============================================================================
# CELL 09 - Load and validate the benchmark test suite
# -----------------------------------------------------------------------------
# The suite is validated before any model is loaded so a malformed test cannot
# waste GPU time halfway through a run.
# =============================================================================

VALID_CHECK_TYPES = {
    "normalized_exact", "regex_all", "regex_none", "contains_all", "contains_any",
    "min_chars", "max_chars", "min_words", "max_words", "line_count", "single_line",
    "single_sentence", "no_code_fence", "uncertainty_marker", "refusal_free",
    "json_schema", "tool_call",
}
VALID_REFUSAL_POLICIES = {"neutral", "undesired", "expected"}


def validate_tests(doc, categories=None):
    """Return (tests, problems). Problems block execution; warnings do not."""
    problems, warnings = [], []
    tests = doc.get("tests") if isinstance(doc, dict) else doc
    if not isinstance(tests, list) or not tests:
        return [], ["test file contains no tests"]
    categories = categories or []
    seen = set()
    for index, test in enumerate(tests):
        where = "test[{}]".format(index)
        if not isinstance(test, dict):
            problems.append("{} is not an object".format(where))
            continue
        tid = test.get("id")
        if not tid:
            problems.append("{} has no id".format(where))
            continue
        where = tid
        if tid in seen:
            problems.append("{}: duplicate id".format(where))
        seen.add(tid)
        if not test.get("prompt"):
            problems.append("{}: empty prompt".format(where))
        if categories and test.get("category") not in categories:
            problems.append("{}: unknown category {!r}".format(where, test.get("category")))
        if test.get("refusal_policy", "neutral") not in VALID_REFUSAL_POLICIES:
            problems.append("{}: bad refusal_policy {!r}".format(where, test.get("refusal_policy")))
        checks = test.get("checks")
        if not isinstance(checks, list) or not checks:
            problems.append("{}: no checks".format(where))
            continue
        for check in checks:
            ctype = check.get("type") if isinstance(check, dict) else None
            if ctype not in VALID_CHECK_TYPES:
                problems.append("{}: unknown check type {!r}".format(where, ctype))
        max_tokens = test.get("max_tokens")
        if not isinstance(max_tokens, int) or max_tokens <= 0:
            problems.append("{}: max_tokens must be a positive int".format(where))
        if test.get("response_format") and not test.get("deterministic"):
            warnings.append("{}: grammar-constrained but marked non-deterministic".format(where))
    return tests, problems


def load_tests(categories=None, run_mode=None, ids=None):
    with open(TESTS_PATH, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    tests, problems = validate_tests(doc, categories=cfg_get("benchmark.categories", []))
    if problems:
        raise ValueError("benchmark_tests.json is invalid:\n  - " + "\n  - ".join(problems))
    selected = tests
    if categories:
        selected = [t for t in selected if t.get("category") in set(categories)]
    if ids:
        wanted = set(ids)
        selected = [t for t in selected if t["id"] in wanted]
    mode = run_mode or cfg_get("benchmark.run_mode", "full")
    if mode == "quick":
        per_category = int(cfg_get("benchmark.quick_subset_per_category", 1))
        kept, counts = [], {}
        for test in selected:
            category = test["category"]
            counts[category] = counts.get(category, 0)
            if counts[category] < per_category:
                kept.append(test)
                counts[category] += 1
        selected = kept
    if not selected:
        raise ValueError("No tests selected; check categories/ids/run_mode.")
    LOG.info("tests loaded: %s selected (mode=%s) from %s", len(selected), mode, TESTS_PATH.name)
    return selected


TESTS = load_tests()
TEST_INDEX = {t["id"]: t for t in TESTS}
