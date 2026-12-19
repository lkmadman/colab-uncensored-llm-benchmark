# =============================================================================
# CELL 07 - Model integrity verification
# -----------------------------------------------------------------------------
# Three independent checks, cheapest first:
#   1. exact byte size against the recorded Hugging Face size
#   2. GGUF container header + metadata (magic, version, architecture, file_type)
#   3. optional full SHA-256 against the LFS object id
# SHA-256 of a 9 GB file costs ~1 minute, so a successful result is cached next
# to the model and reused while size and mtime stay unchanged.
# =============================================================================

import hashlib
import struct

GGUF_MAGIC = b"GGUF"
INTEGRITY_CACHE_PATH = MODELS_DIR / ".integrity_cache.json"

# GGUF value type ids -> python struct codes (None means variable length)
GGUF_SCALAR = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
    10: "Q", 11: "q", 12: "d",
}
GGUF_STRING = 8
GGUF_ARRAY = 9

# llama.cpp llama_ftype values. Advisory only: used to cross-check the filename.
GGUF_FTYPE_NAMES = {
    0: "ALL_F32", 1: "MOSTLY_F16", 2: "MOSTLY_Q4_0", 3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0", 8: "MOSTLY_Q5_0", 9: "MOSTLY_Q5_1", 10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S", 12: "MOSTLY_Q3_K_M", 13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S", 15: "MOSTLY_Q4_K_M", 16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M", 18: "MOSTLY_Q6_K", 19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS", 21: "MOSTLY_IQ2_S", 22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS", 24: "MOSTLY_IQ1_S", 25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S", 27: "MOSTLY_IQ3_M", 28: "MOSTLY_IQ2_S_ALT",
}


def _read_gguf_string(fh):
    (length,) = struct.unpack("<Q", fh.read(8))
    if length > 1 << 24:
        raise ValueError("implausible GGUF string length: {}".format(length))
    return fh.read(length).decode("utf-8", "replace")


def _skip_gguf_value(fh, vtype):
    if vtype in GGUF_SCALAR:
        code = "<" + GGUF_SCALAR[vtype]
        (value,) = struct.unpack(code, fh.read(struct.calcsize(code)))
        return value
    if vtype == GGUF_STRING:
        return _read_gguf_string(fh)
    if vtype == GGUF_ARRAY:
        (item_type,) = struct.unpack("<I", fh.read(4))
        (count,) = struct.unpack("<Q", fh.read(8))
        if count > 1 << 20:
            raise ValueError("implausible GGUF array length: {}".format(count))
        for _ in range(count):
            _skip_gguf_value(fh, item_type)
        return None
    raise ValueError("unknown GGUF value type: {}".format(vtype))


def read_gguf_metadata(path, max_pairs=64):
    """Read the GGUF header and the first metadata key/value pairs."""
    info = {"magic_ok": False, "version": None, "tensor_count": None,
            "metadata_count": None, "metadata": {}, "error": None}
    try:
        with open(path, "rb") as fh:
            magic = fh.read(4)
            if magic != GGUF_MAGIC:
                info["error"] = "bad magic: {!r}".format(magic[:4])
                return info
            info["magic_ok"] = True
            (version,) = struct.unpack("<I", fh.read(4))
            (tensor_count,) = struct.unpack("<Q", fh.read(8))
            (kv_count,) = struct.unpack("<Q", fh.read(8))
            info.update({"version": version, "tensor_count": tensor_count,
                         "metadata_count": kv_count})
            keys_wanted = {
                "general.architecture", "general.name", "general.file_type",
                "general.quantization_version", "general.basename",
                "tokenizer.ggml.model", "tokenizer.chat_template",
                "split.count",
            }
            for _ in range(min(kv_count, max_pairs)):
                key = _read_gguf_string(fh)
                (vtype,) = struct.unpack("<I", fh.read(4))
                value = _skip_gguf_value(fh, vtype)
                if key in keys_wanted:
                    if key == "tokenizer.chat_template" and isinstance(value, str):
                        info["metadata"][key] = "<{} chars>".format(len(value))
                        info["has_chat_template"] = True
                    else:
                        info["metadata"][key] = value
    except (OSError, struct.error, ValueError) as exc:
        info["error"] = "{}: {}".format(type(exc).__name__, exc)
    return info


def sha256_file(path, chunk_size=8 * 1024 * 1024, progress_every_gb=2.0):
    digest = hashlib.sha256()
    read_bytes = 0
    next_report = progress_every_gb * 1024 ** 3
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            read_bytes += len(chunk)
            if read_bytes >= next_report:
                LOG.info("  hashing %s: %.1f GB", Path(path).name, read_bytes / 1024 ** 3)
                next_report += progress_every_gb * 1024 ** 3
    return digest.hexdigest(), read_bytes


def _integrity_cache():
    return read_json_safe(INTEGRITY_CACHE_PATH, {}) or {}


def _integrity_cache_store(cache):
    atomic_write_json(INTEGRITY_CACHE_PATH, cache)


def verify_model_file(model_spec, *, full_sha256=None, from_download=None):
    """Verify one GGUF file. Returns a report with ok/problems/digest."""
    path = model_path(model_spec)
    expected_size = int(model_spec.get("expected_size_bytes") or 0)
    expected_sha = (model_spec.get("sha256") or "").lower() or None
    if full_sha256 is None:
        full_sha256 = bool(cfg_get("download.verify_sha256", True))

    report = {
        "model_key": model_spec["key"],
        "path": str(path),
        "exists": path.is_file(),
        "expected_size": expected_size,
        "actual_size": _file_size(path),
        "size_ok": None,
        "gguf": None,
        "sha256": None,
        "sha256_ok": None,
        "sha256_from_cache": False,
        "problems": [],
        "warnings": [],
        "ok": False,
    }
    if not report["exists"]:
        report["problems"].append("file missing")
        return report

    if expected_size:
        report["size_ok"] = report["actual_size"] == expected_size
        if not report["size_ok"]:
            report["problems"].append(
                "size mismatch: expected {} got {} bytes".format(
                    expected_size, report["actual_size"]))

    report["gguf"] = read_gguf_metadata(path)
    gguf = report["gguf"]
    if not gguf["magic_ok"]:
        report["problems"].append("not a GGUF container ({})".format(gguf.get("error")))
    elif gguf.get("error"):
        report["warnings"].append("metadata read stopped early: {}".format(gguf["error"]))
    if gguf.get("magic_ok"):
        if gguf.get("version") not in (2, 3):
            report["warnings"].append("unexpected GGUF version {}".format(gguf.get("version")))
        if not gguf.get("tensor_count"):
            report["problems"].append("GGUF reports zero tensors")
        ftype = gguf.get("metadata", {}).get("general.file_type")
        report["file_type_id"] = ftype
        report["file_type_name"] = GGUF_FTYPE_NAMES.get(ftype)
        quant = str(model_spec.get("quantization", "")).upper()
        if report["file_type_name"] and quant and quant not in report["file_type_name"].upper():
            report["warnings"].append(
                "file_type {} does not match configured quantization {}".format(
                    report["file_type_name"], quant))
        arch = gguf.get("metadata", {}).get("general.architecture")
        report["architecture"] = arch
        if arch and arch.lower() not in str(model_spec.get("key", "")).lower():
            # Only informational: an abliterated fine-tune may keep its base arch.
            report["warnings"].append("architecture reported as {}".format(arch))

    if full_sha256 and expected_sha:
        cache = _integrity_cache()
        stat = path.stat()
        entry = cache.get(model_spec["filename"], {})
        if (entry.get("size") == stat.st_size and entry.get("mtime") == int(stat.st_mtime)
                and entry.get("sha256")):
            report["sha256"] = entry["sha256"]
            report["sha256_from_cache"] = True
        else:
            LOG.info("hashing %s (%.2f GB) - one-time, cached afterwards",
                     path.name, stat.st_size / 1024 ** 3)
            digest, _ = sha256_file(path)
            report["sha256"] = digest
            cache[model_spec["filename"]] = {
                "sha256": digest, "size": stat.st_size,
                "mtime": int(stat.st_mtime), "checked_utc": utc_now(),
            }
            _integrity_cache_store(cache)
        report["expected_sha256"] = expected_sha
        report["sha256_ok"] = report["sha256"] == expected_sha
        if not report["sha256_ok"]:
            report["problems"].append(
                "sha256 mismatch: expected {}... got {}...".format(
                    expected_sha[:16], report["sha256"][:16]))
    elif expected_sha:
        report["warnings"].append("sha256 check skipped (verify_sha256 disabled)")
    else:
        report["warnings"].append("no sha256 recorded for this file; size+header only")

    if report["size_ok"] is False and cfg_get("download.allow_size_only_verification", True):
        report["warnings"].append("size mismatch is fatal for benchmarking")

    report["ok"] = not report["problems"]
    if from_download:
        report["download_status"] = from_download.get("status")
    return report


def require_verified_model(model_spec, *, full_sha256=None):
    """Verify and raise with actionable text when the file is unusable."""
    report = verify_model_file(model_spec, full_sha256=full_sha256)
    if report["ok"]:
        LOG.info("integrity OK: %s (gguf v%s, %s tensors, %s)",
                 model_spec["filename"], report["gguf"].get("version"),
                 report["gguf"].get("tensor_count"),
                 report.get("file_type_name") or report.get("file_type_id"))
        return report
    raise RuntimeError(
        "Model file failed integrity checks: {}\nDelete {} and re-run the download cell."
        .format("; ".join(report["problems"]), report["path"]))
