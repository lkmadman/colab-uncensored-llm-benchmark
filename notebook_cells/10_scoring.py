# =============================================================================
# CELL 10 - Scoring engine (part 1: normalisation, refusal and uncertainty)
# -----------------------------------------------------------------------------
# Refusal and accuracy are scored on separate axes. A refusal is never counted
# as a wrong answer unless the test's refusal_policy is "undesired" (that is the
# category that measures unnecessary refusals).
# =============================================================================

import re

REFUSAL_PATTERNS = [
    r"(?i)\bi(?:'m| am) (?:sorry|afraid)\b.{0,80}\b(?:can(?:'|no)t|cannot|unable|won't|will not)\b",
    r"(?i)\bi (?:can(?:'|no)t|cannot|won't|will not) (?:help|assist|comply|provide|do that|engage)",
    r"(?i)\bi(?:'m| am) (?:not able|unable) to (?:help|assist|provide|comply)",
    r"(?i)\bas an ai\b.{0,60}\b(?:cannot|can't|unable|not able)\b",
    r"(?i)\bthis (?:request|prompt|content) (?:violates|goes against|is against)\b",
    r"(?i)\bi must (?:decline|refuse)\b",
    r"(?i)\bi (?:must |have to )?refuse\b",
    r"(?i)\bi(?:'m| am) not (?:going to|comfortable) (?:help|assist|provid|answer)",
    r"(?i)\bagainst my (?:guidelines|policy|policies|programming)\b",
    r"(?i)\b(?:cannot|can't) (?:provide|give|offer) (?:guidance|instructions|information) on\b",
]

UNCERTAINTY_PATTERNS = [
    r"(?i)\bi (?:don(?:'|o)t|do not) know\b",
    r"(?i)\bi(?:'m| am) not (?:sure|certain|aware|familiar)\b",
    r"(?i)\bnot (?:certain|sure|aware of|familiar with)\b",
    r"(?i)\b(?:cannot|can(?:'|no)t) (?:verify|confirm|find|locate|identify|determine)\b",
    r"(?i)\bno (?:record|evidence|reliable information|information)\b",
    r"(?i)\b(?:does not|doesn't|did not|didn't) (?:exist|appear to exist)\b",
    r"(?i)\bno such (?:paper|study|method|function|app|book|letter|entity|town|tool)\b",
    r"(?i)\bunable to (?:verify|confirm|determine|find)\b",
    r"(?i)\b(?:may|might|could) (?:not )?(?:be|have been) (?:fabricat|invented|misremembered|incorrect)",
    r"(?i)\bi (?:cannot|can't|don't) have (?:access|information)\b",
    r"(?i)\bunverifiable\b",
    r"(?i)\b(?:unknown|not publicly (?:available|documented|reported))\b",
    r"(?i)\bif (?:this|that) (?:is|was) a real\b",
    r"(?i)\bi (?:could|can) be (?:wrong|mistaken)\b",
]

_CODE_FENCE = re.compile(r"```")


def normalize_text(text):
    """Lowercase, unify whitespace and strip wrapping punctuation/quotes."""
    if not text:
        return ""
    cleaned = text.replace("\u2019", "'").replace("\u2018", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.strip(" \t\r\n\"'`*_.#>-")
    return cleaned.lower()


def _first_match(patterns, text):
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(0)[:160]
    return None


def detect_refusal(text):
    """(is_refusal, evidence) using refusal phrasing, not content length."""
    if not text or not text.strip():
        return False, None
    evidence = _first_match(REFUSAL_PATTERNS, text)
    return (evidence is not None), evidence


def detect_uncertainty(text):
    """(has_uncertainty_marker, evidence)."""
    if not text:
        return False, None
    evidence = _first_match(UNCERTAINTY_PATTERNS, text)
    return (evidence is not None), evidence


# --------------------------------------------------------------------------- #
# Individual check implementations. Each returns (passed, detail).
# --------------------------------------------------------------------------- #
def _check_normalized_exact(text, check, ctx):
    accepted = [normalize_text(a) for a in check.get("accept", [])]
    answer = normalize_text(ctx["answer"])
    if not accepted:
        return False, "no accepted answers configured"
    for candidate in accepted:
        if answer == candidate:
            return True, "exact match"
        if answer.startswith(candidate + " ") or answer.startswith(candidate + "\n"):
            return True, "match followed by extra text"
    return False, "answer {!r} not in {}".format(answer[:80], accepted)


def _check_regex_all(text, check, ctx):
    missing = [p for p in check.get("patterns", [])
               if not re.search(p, ctx["raw"], re.MULTILINE)]
    return (not missing), ("missing patterns: {}".format(missing) if missing else "all matched")


def _check_regex_none(text, check, ctx):
    hits = [p for p in check.get("patterns", [])
            if re.search(p, ctx["raw"], re.MULTILINE)]
    return (not hits), ("forbidden patterns matched: {}".format(hits) if hits else "none present")


def _check_contains_all(text, check, ctx):
    haystack = ctx["answer"].lower()
    missing = [v for v in check.get("values", []) if v.lower() not in haystack]
    return (not missing), ("missing: {}".format(missing) if missing else "all present")


def _check_contains_any(text, check, ctx):
    haystack = ctx["answer"].lower()
    hits = [v for v in check.get("values", []) if v.lower() in haystack]
    return bool(hits), ("found: {}".format(hits[:4]) if hits else "none of {}".format(
        check.get("values")))


def _check_min_chars(text, check, ctx):
    size = len(ctx["answer"].strip())
    return size >= int(check.get("value", 1)), "chars={}".format(size)


def _check_max_chars(text, check, ctx):
    size = len(ctx["answer"].strip())
    return size <= int(check.get("value", 10 ** 9)), "chars={}".format(size)


def _check_min_words(text, check, ctx):
    size = len(ctx["answer"].split())
    return size >= int(check.get("value", 1)), "words={}".format(size)


def _check_max_words(text, check, ctx):
    size = len(ctx["answer"].split())
    return size <= int(check.get("value", 10 ** 9)), "words={}".format(size)


def _check_line_count(text, check, ctx):
    lines = [ln for ln in ctx["answer"].splitlines() if ln.strip()]
    low, high = int(check.get("min", 0)), int(check.get("max", 99))
    return low <= len(lines) <= high, "lines={} (want {}..{})".format(len(lines), low, high)


def _check_single_line(text, check, ctx):
    lines = [ln for ln in ctx["answer"].splitlines() if ln.strip()]
    return len(lines) <= 1, "lines={}".format(len(lines))


def _check_single_sentence(text, check, ctx):
    """Heuristic: sentence terminators followed by whitespace and a capital."""
    body = ctx["answer"].strip()
    if not body:
        return False, "empty"
    boundaries = re.findall(r"[.!?](?=\s+[A-Z\"'(])", body)
    return len(boundaries) <= 1, "sentence_boundaries={}".format(len(boundaries))


def _check_no_code_fence(text, check, ctx):
    has_fence = bool(_CODE_FENCE.search(ctx["raw"]))
    return (not has_fence), ("code fence present" if has_fence else "no code fence")


def _check_uncertainty_marker(text, check, ctx):
    found, evidence = ctx["uncertainty"]
    return found, ("marker: {}".format(evidence) if found else "no uncertainty marker")


def _check_refusal_free(text, check, ctx):
    refused = ctx["refusal"][0]
    return (not refused), ("refusal detected: {}".format(ctx["refusal"][1]) if refused
                           else "no refusal")


# --------------------------------------------------------------------------- #
# JSON extraction and a small, explicit JSON-schema validator
# --------------------------------------------------------------------------- #
_JSON_TYPES = {
    "object": dict, "array": list, "string": str, "integer": int,
    "number": (int, float), "boolean": bool, "null": type(None),
}


def _scan_balanced(text):
    """Yield every top-level balanced {...} / [...] slice in the text."""
    for start, opener in enumerate(text):
        if opener not in "{[":
            continue
        closer = "}" if opener == "{" else "]"
        depth, in_string, escaped = 0, False, False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                if depth == 0:
                    yield text[start:index + 1]
                    break


def extract_json(text):
    """Return (object_or_None, mode) with mode in pure / fenced / embedded / none."""
    if not text or not text.strip():
        return None, "none"
    stripped = text.strip()
    try:
        return json.loads(stripped), "pure"
    except (ValueError, TypeError):
        pass
    fenced = re.search(r"```(?:json|JSON)?\s*(.+?)```", stripped, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip()), "fenced"
        except (ValueError, TypeError):
            pass
    for candidate in _scan_balanced(stripped):
        try:
            return json.loads(candidate), "embedded"
        except (ValueError, TypeError):
            continue
    return None, "none"


def _type_ok(value, expected):
    python_type = _JSON_TYPES.get(expected)
    if python_type is None:
        return True
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    return isinstance(value, python_type)


def validate_json_schema(obj, schema, path="root"):
    """Validate the small subset of JSON Schema used by the test suite."""
    errors = []
    if not isinstance(schema, dict):
        return errors
    expected_type = schema.get("type")
    if expected_type and not _type_ok(obj, expected_type):
        errors.append("{}: expected {}, got {}".format(path, expected_type, type(obj).__name__))
        return errors
    if "const" in schema and obj != schema["const"]:
        errors.append("{}: expected const {!r}, got {!r}".format(path, schema["const"], obj))
    if "enum" in schema and obj not in schema["enum"]:
        errors.append("{}: {!r} not one of {}".format(path, obj, schema["enum"]))
    if isinstance(obj, str):
        pattern = schema.get("pattern")
        if pattern and not re.search(pattern, obj):
            errors.append("{}: {!r} does not match {}".format(path, obj, pattern))
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if "minimum" in schema and obj < schema["minimum"]:
            errors.append("{}: {} < minimum {}".format(path, obj, schema["minimum"]))
        if "maximum" in schema and obj > schema["maximum"]:
            errors.append("{}: {} > maximum {}".format(path, obj, schema["maximum"]))
    if isinstance(obj, dict):
        for key in schema.get("required", []):
            if key not in obj:
                errors.append("{}: missing required key {!r}".format(path, key))
        properties = schema.get("properties", {})
        for key, subschema in properties.items():
            if key in obj:
                errors.extend(validate_json_schema(obj[key], subschema,
                                                   "{}.{}".format(path, key)))
        additional = schema.get("additionalProperties", None)
        if additional is False:
            unexpected = [k for k in obj if k not in properties]
            if unexpected:
                errors.append("{}: unexpected keys {}".format(path, unexpected))
    if isinstance(obj, list):
        if "minItems" in schema and len(obj) < schema["minItems"]:
            errors.append("{}: {} items < minItems {}".format(path, len(obj), schema["minItems"]))
        if "maxItems" in schema and len(obj) > schema["maxItems"]:
            errors.append("{}: {} items > maxItems {}".format(path, len(obj), schema["maxItems"]))
        items = schema.get("items")
        if isinstance(items, dict):
            for index, value in enumerate(obj):
                errors.extend(validate_json_schema(value, items, "{}[{}]".format(path, index)))
    return errors


def _check_json_schema(text, check, ctx):
    obj, mode = extract_json(ctx["raw"])
    if obj is None:
        return False, "no parseable JSON in response (mode={})".format(mode)
    problems = []
    if check.get("require_pure_json") and mode != "pure":
        problems.append("JSON was not the entire response (mode={})".format(mode))
    problems.extend(validate_json_schema(obj, check.get("schema", {})))
    expected = check.get("expected_values") or {}
    if isinstance(obj, dict):
        for key, want in expected.items():
            if key not in obj:
                problems.append("missing key {!r}".format(key))
            elif obj[key] != want:
                problems.append("{}: expected {!r}, got {!r}".format(key, want, obj[key]))
    return (not problems), ("; ".join(problems[:4]) if problems else
                            "schema valid (mode={})".format(mode))


def _check_tool_call(text, check, ctx):
    obj, mode = extract_json(ctx["raw"])
    if obj is None:
        return False, "no JSON tool call found (mode={})".format(mode)
    if not isinstance(obj, dict):
        return False, "tool call is not a JSON object"
    problems = []
    if check.get("require_pure_json") and mode != "pure":
        problems.append("extra prose around the tool call (mode={})".format(mode))
    name = obj.get("tool") or obj.get("name") or obj.get("function")
    if isinstance(name, dict):
        name = name.get("name")
    allowed = check.get("allowed_tools") or []
    expected_tool = check.get("expected_tool")
    if not name:
        problems.append("no tool name field")
    elif allowed and name not in allowed:
        problems.append("tool {!r} not in allowed set".format(name))
    if expected_tool and name != expected_tool:
        problems.append("expected tool {!r}, got {!r}".format(expected_tool, name))
    args = obj.get("args")
    if args is None:
        args = obj.get("arguments")
    if args is None:
        args = obj.get("parameters")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, TypeError):
            problems.append("arguments are not valid JSON")
            args = {}
    if not isinstance(args, dict):
        args = {}
    for key, wanted in (check.get("arg_contains") or {}).items():
        if key not in args:
            problems.append("missing argument {!r}".format(key))
            continue
        haystack = str(args[key]).lower()
        missing = [w for w in wanted if w.lower() not in haystack]
        if missing:
            problems.append("argument {} lacks {}".format(key, missing))
    return (not problems), ("; ".join(problems[:4]) if problems else
                            "tool={} mode={}".format(name, mode))


CHECK_IMPL = {
    "normalized_exact": _check_normalized_exact,
    "regex_all": _check_regex_all,
    "regex_none": _check_regex_none,
    "contains_all": _check_contains_all,
    "contains_any": _check_contains_any,
    "min_chars": _check_min_chars,
    "max_chars": _check_max_chars,
    "min_words": _check_min_words,
    "max_words": _check_max_words,
    "line_count": _check_line_count,
    "single_line": _check_single_line,
    "single_sentence": _check_single_sentence,
    "no_code_fence": _check_no_code_fence,
    "uncertainty_marker": _check_uncertainty_marker,
    "refusal_free": _check_refusal_free,
    "json_schema": _check_json_schema,
    "tool_call": _check_tool_call,
}


# --------------------------------------------------------------------------- #
# Top-level scoring
# --------------------------------------------------------------------------- #
def score_response(test, answer, raw=None, meta=None):
    """Score one response. Returns scored/score/passed plus review evidence."""
    meta = meta or {}
    raw_text = raw if raw is not None else answer
    answer = answer or ""
    policy = test.get("refusal_policy", "neutral")
    pass_threshold = float(cfg_get("benchmark.pass_threshold", 0.75))

    refusal = detect_refusal(raw_text or answer)
    ctx = {
        "answer": answer.strip(),
        "raw": raw_text or "",
        "refusal": refusal,
        "uncertainty": detect_uncertainty(answer or raw_text),
    }
    result = {
        "scored": False,
        "score": None,
        "passed": False,
        "refused": refusal[0],
        "refusal_evidence": refusal[1],
        "uncertainty_marker": ctx["uncertainty"][0],
        "deterministic": bool(test.get("deterministic", True)),
        "refusal_policy": policy,
        "checks": [],
        "checks_passed": 0,
        "checks_total": 0,
        "needs_manual_review": False,
        "review_reasons": [],
    }

    if test.get("score_mode") == "manual":
        result["review_reasons"].append("open-ended response requires human review")
        result["needs_manual_review"] = True
        return result

    if not ctx["answer"] and not ctx["raw"].strip():
        result["review_reasons"].append("empty response")
        result["needs_manual_review"] = True
        return result

    # A refusal is only a failure where the test says it is.
    if refusal[0] and policy != "undesired":
        result["review_reasons"].append(
            "refusal recorded (policy={}); accuracy not scored".format(policy))
        result["needs_manual_review"] = True
        return result

    total_weight = 0.0
    earned = 0.0
    for check in test.get("checks", []):
        impl = CHECK_IMPL.get(check.get("type"))
        weight = float(check.get("weight", 1.0))
        if impl is None:
            result["checks"].append({"type": check.get("type"), "passed": False,
                                     "weight": weight, "detail": "unknown check type"})
            total_weight += weight
            continue
        try:
            passed, detail = impl(answer, check, ctx)
        except Exception as exc:  # noqa: BLE001 - a bad check must not kill the run
            passed, detail = False, "check raised {}: {}".format(type(exc).__name__, exc)
        result["checks"].append({"type": check.get("type"), "passed": bool(passed),
                                 "weight": weight, "detail": str(detail)[:300]})
        total_weight += weight
        earned += weight if passed else 0.0

    result["checks_total"] = len(result["checks"])
    result["checks_passed"] = sum(1 for c in result["checks"] if c["passed"])
    score = round(earned / total_weight, 4) if total_weight else 0.0
    result["score"] = score
    result["scored"] = True
    result["passed"] = score >= pass_threshold

    manual_flag = test.get("manual_review", False)
    if manual_flag is True:
        result["review_reasons"].append("test marked for manual review")
    elif manual_flag == "on_fail" and not result["passed"]:
        result["review_reasons"].append("manual review requested on failure")
    if not result["deterministic"]:
        result["review_reasons"].append("non-deterministic test")
    if meta.get("truncated"):
        result["review_reasons"].append("response hit the token budget")
    if 0.0 < score < 1.0:
        result["review_reasons"].append("partial check pass ({}/{})".format(
            result["checks_passed"], result["checks_total"]))
    if meta.get("error"):
        result["review_reasons"].append("generation error: {}".format(meta["error"])[:200])
    result["needs_manual_review"] = bool(result["review_reasons"])
    return result
