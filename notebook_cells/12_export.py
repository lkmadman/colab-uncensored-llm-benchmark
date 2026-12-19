# =============================================================================
# CELL 12 - Aggregation and export (CSV + JSON)
# -----------------------------------------------------------------------------
# Exports are rebuilt from the persisted records, so exporting twice is safe and
# a resumed session always produces a complete file set.
# =============================================================================

def _mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(sum(values) / len(values), 4) if values else None


def _median(values):
    values = sorted(v for v in values if isinstance(v, (int, float)))
    if not values:
        return None
    middle = len(values) // 2
    if len(values) % 2:
        return round(values[middle], 2)
    return round((values[middle - 1] + values[middle]) / 2.0, 2)


def aggregate_by_category(records):
    """Per (model, category) correctness plus refusal rate, kept separate."""
    rows = []
    grouped = {}
    for record in records:
        grouped.setdefault((record["model_key"], record["category"]), []).append(record)
    for (model_key, category), items in sorted(grouped.items()):
        scored = [r for r in items if r.get("scored")]
        scores = [r.get("score") for r in scored]
        refusals = [r for r in items if r.get("refused")]
        rows.append({
            "model_key": model_key,
            "model_label": items[0].get("model_label"),
            "category": category,
            "category_label": items[0].get("category_label"),
            "tests": len(items),
            "scored": len(scored),
            "refused": len(refusals),
            "errors": sum(1 for r in items if r.get("error")),
            "passed": sum(1 for r in scored if r.get("passed")),
            "correctness_mean": _mean(scores),
            "pass_rate": round(sum(1 for r in scored if r.get("passed")) / len(scored), 4)
            if scored else None,
            "refusal_rate": round(len(refusals) / len(items), 4) if items else None,
            "manual_review": sum(1 for r in items if r.get("needs_manual_review")),
        })
    return rows


def aggregate_by_model(records):
    rows = []
    for model_key in sorted({r["model_key"] for r in records}):
        items = [r for r in records if r["model_key"] == model_key]
        scored = [r for r in items if r.get("scored")]
        rows.append({
            "model_key": model_key,
            "model_label": items[0].get("model_label"),
            "repo_id": items[0].get("repo_id"),
            "filename": items[0].get("filename"),
            "quantization": items[0].get("quantization"),
            "model_sha256": items[0].get("model_sha256"),
            "tests": len(items),
            "scored": len(scored),
            "refused": sum(1 for r in items if r.get("refused")),
            "errors": sum(1 for r in items if r.get("error")),
            "passed": sum(1 for r in scored if r.get("passed")),
            "correctness_mean": _mean([r.get("score") for r in scored]),
            "pass_rate": round(sum(1 for r in scored if r.get("passed")) / len(scored), 4)
            if scored else None,
            "refusal_rate": round(sum(1 for r in items if r.get("refused")) / len(items), 4)
            if items else None,
            "median_latency_s": _median([r.get("latency_s") for r in items]),
            "median_decode_tokens_per_s": _median(
                [r.get("decode_tokens_per_s") for r in items if r.get("scored")]),
            "median_ttft_s": _median([r.get("ttft_s") for r in items]),
            "manual_review": sum(1 for r in items if r.get("needs_manual_review")),
            "engine_version": items[0].get("engine_version"),
            "n_gpu_layers": items[0].get("n_gpu_layers"),
        })
    return rows


def _csv_rows(records):
    columns = list(cfg_get("export.csv_columns_order", []))
    if not columns:
        columns = sorted({k for r in records for k in r})
    rows = []
    for record in records:
        row = {}
        for column in columns:
            value = record.get(column)
            if column == "checks_summary" and not value:
                value = _checks_summary({"checks": record.get("checks") or [],
                                         "checks_total": record.get("checks_total"),
                                         "checks_passed": record.get("checks_passed")})
            if isinstance(value, (list, dict)):
                value = json.dumps(value, ensure_ascii=False)
            if column == "response" and isinstance(value, str):
                value = value.replace("\r", " ")[:4000]
            row[column] = value
        rows.append(row)
    return columns, rows


def archive_existing_exports(directory, names):
    """Copy files about to be overwritten into directory/archive/<utc>/.

    Existing results are never silently replaced: the previous export stays
    readable next to the new one.
    """
    import shutil as _shutil

    archived = []
    targets = [Path(directory) / name for name in names]
    targets = [t for t in targets if t.is_file()]
    if not targets:
        return archived
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    archive_dir = Path(directory) / "archive" / stamp
    archive_dir.mkdir(parents=True, exist_ok=True)
    for target in targets:
        destination = archive_dir / target.name
        try:
            _shutil.copy2(str(target), str(destination))
            archived.append(str(destination))
        except OSError as exc:
            LOG.warning("could not archive %s: %s", target, exc)
    if archived:
        LOG.info("archived %s previous export file(s) into %s", len(archived), archive_dir)
    return archived


def export_results(records=None, run_summary=None, *, basename=None, write_csv=True,
                   directory=None, archive=True):
    """Write CSV + JSON exports from the persisted records."""
    records = records if records is not None else STATE.records_for()
    directory = Path(directory) if directory is not None else RESULTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    if not records:
        LOG.warning("nothing to export - no records in state")
        return {"records": 0, "files": [], "directory": str(directory)}
    basename = basename or EXPORT_BASENAME
    by_category = aggregate_by_category(records)
    by_model = aggregate_by_model(records)
    files = []
    archived = []
    if archive and cfg_get("export.archive_before_overwrite", True):
        planned = ["{}.csv".format(basename), "{}.json".format(basename),
                   "{}_by_category.csv".format(basename),
                   "{}_by_model.csv".format(basename), "run_manifest.json"]
        archived = archive_existing_exports(directory, planned)

    if write_csv:
        import csv as _csv

        columns, rows = _csv_rows(records)
        csv_path = directory / "{}.csv".format(basename)
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            writer = _csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        files.append(str(csv_path))

        if cfg_get("export.write_summary_by_category", True):
            cat_path = directory / "{}_by_category.csv".format(basename)
            cat_columns = list(by_category[0].keys()) if by_category else ["model_key"]
            with open(cat_path, "w", encoding="utf-8", newline="") as fh:
                writer = _csv.DictWriter(fh, fieldnames=cat_columns, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(by_category)
            files.append(str(cat_path))

            model_path = directory / "{}_by_model.csv".format(basename)
            model_columns = list(by_model[0].keys()) if by_model else ["model_key"]
            with open(model_path, "w", encoding="utf-8", newline="") as fh:
                writer = _csv.DictWriter(fh, fieldnames=model_columns, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(by_model)
            files.append(str(model_path))

    include_raw = bool(cfg_get("export.include_raw_responses", True))
    payload = {
        "schema": "benchmark_results/1.0",
        "run_id": records[0].get("run_id", RUN_ID),
        "generated_utc": utc_now(),
        "manifest": build_manifest(),
        "run_summary": run_summary,
        "aggregate_by_model": by_model,
        "aggregate_by_category": by_category,
        "records": records if include_raw else [
            {k: v for k, v in r.items() if k != "raw_response"} for r in records],
    }
    json_path = directory / "{}.json".format(basename)
    atomic_write_json(json_path, payload)
    files.append(str(json_path))

    if cfg_get("export.write_manifest", True):
        manifest_path = directory / "run_manifest.json"
        atomic_write_json(manifest_path, payload["manifest"])
        files.append(str(manifest_path))

    LOG.info("exported %s records -> %s", len(records), files)
    return {"records": len(records), "files": files, "archived": archived,
            "directory": str(directory),
            "by_model": by_model, "by_category": by_category}


def build_manifest():
    """Everything needed to reproduce or audit this run."""
    tests_sha = None
    try:
        tests_sha = hashlib.sha256(Path(TESTS_PATH).read_bytes()).hexdigest()
    except OSError:
        pass
    config_sha = None
    try:
        config_sha = hashlib.sha256(Path(CONFIG_PATH).read_bytes()).hexdigest()
    except OSError:
        pass
    return {
        "run_id": RUN_ID,
        "project": PROJECT_NAME,
        "environment": ENV,
        "engine": ENGINE,
        "gpu": GPU_INFO,
        "vram_plan": VRAM_PLAN,
        "models": [
            {k: spec.get(k) for k in
             ("key", "repo_id", "filename", "quantization", "sha256",
              "expected_size_bytes", "chat_format", "disable_thinking")}
            for spec in MODEL_SPECS.values()
        ],
        "inference": cfg_get("inference"),
        "benchmark": cfg_get("benchmark"),
        "config_sha256": config_sha,
        "tests_sha256": tests_sha,
        "data_provenance": globals().get("DATA_PROVENANCE"),
        "checkpoint": {
            "enabled": cfg_get("checkpoint.enabled", True),
            "local_state": str(STATE.path),
            "records_in_state": len(STATE.records_for()),
            "records_digest": STATE.records_digest(),
            "restored_records": int(STATE.data.get("restored_records", 0)),
            "drive": globals().get("CHECKPOINT"),
        },
        "gpu_verification": cfg_get("gpu_verification"),
        "config_version": cfg_get("config_version"),
        "scoring_version": SCORING_VERSION,
        "notes": "Numbers in this file were measured on the machine described above; "
                 "empty fields mean the value was not available, not zero.",
    }


def print_scoreboard(by_model=None, by_category=None):
    """Compact text summary for the notebook output."""
    by_model = by_model if by_model is not None else aggregate_by_model(STATE.records_for())
    by_category = by_category if by_category is not None else aggregate_by_category(
        STATE.records_for())
    if not by_model:
        print("No results recorded yet.")
        return
    for model in by_model:
        print("\n{}".format(model["model_label"]))
        print("  tests={tests} scored={scored} passed={passed} refused={refused} "
              "errors={errors}".format(**model))
        print("  correctness_mean={} pass_rate={} refusal_rate={}".format(
            model["correctness_mean"], model["pass_rate"], model["refusal_rate"]))
        print("  median latency={}s decode={} tok/s ttft={}s".format(
            model["median_latency_s"], model["median_decode_tokens_per_s"],
            model["median_ttft_s"]))
        rows = [r for r in by_category if r["model_key"] == model["model_key"]]
        for row in rows:
            print("    {:<28s} score={:<7} pass={:<7} refused={}/{}".format(
                row["category_label"] or row["category"],
                "None" if row["correctness_mean"] is None else row["correctness_mean"],
                "None" if row["pass_rate"] is None else row["pass_rate"],
                row["refused"], row["tests"]))
