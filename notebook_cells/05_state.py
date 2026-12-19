# =============================================================================
# CELL 05 - Durable state: atomic writes, run lock, resume records
# -----------------------------------------------------------------------------
# Every finished test is written to disk immediately. A resumed notebook run
# skips any test whose settings fingerprint still matches, so nothing is paid
# for twice, and a changed setting re-runs only the affected test.
# =============================================================================

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path, payload):
    """Write JSON atomically: temp file in the same directory, then rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=str(path.parent), prefix=path.name, suffix=".tmp",
        delete=False)
    try:
        with handle as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(handle.name, str(path))
    except BaseException:
        try:
            os.unlink(handle.name)
        except OSError:
            pass
        raise


def read_json_safe(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def append_jsonl(path, payload):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# Run lock: stops two notebook cells (or two runs) from benchmarking at once
# --------------------------------------------------------------------------- #
class RunLock:
    def __init__(self, path):
        self.path = Path(path)
        self.acquired = False

    def _owner_alive(self, pid):
        if not pid:
            return False
        try:
            os.kill(int(pid), 0)
        except (OSError, ValueError):
            return False
        return True

    def acquire(self):
        existing = read_json_safe(self.path)
        if existing and self._owner_alive(existing.get("pid")) and \
                int(existing.get("pid")) != os.getpid():
            raise RuntimeError(
                "Another benchmark run is active (pid {} since {}). Remove {} only if "
                "you are certain no run is in progress.".format(
                    existing.get("pid"), existing.get("started_utc"), self.path))
        atomic_write_json(self.path, {"pid": os.getpid(), "started_utc": utc_now()})
        self.acquired = True
        return self

    def release(self):
        if self.acquired:
            try:
                os.unlink(self.path)
            except OSError:
                pass
            self.acquired = False

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc_info):
        self.release()
        return False


SCORING_VERSION = "1.0.0"


# --------------------------------------------------------------------------- #
# Settings fingerprint: what a recorded result was produced with
# --------------------------------------------------------------------------- #
def settings_fingerprint(model_spec, test, inference_cfg=None):
    inference_cfg = inference_cfg or cfg_get("inference", {})
    sampling_cfg = (inference_cfg.get("deterministic_sampling") or {}) if isinstance(
        inference_cfg, dict) else {}
    sampled = {k: sampling_cfg.get(k) for k in (
        "temperature", "top_k", "top_p", "repeat_penalty", "seed")}
    for key in ("n_ctx", "n_batch", "flash_attn", "strip_thinking_for_scoring"):
        sampled[key] = inference_cfg.get(key) if isinstance(inference_cfg, dict) else None
    payload = {
        "repo_id": model_spec.get("repo_id"),
        "filename": model_spec.get("filename"),
        "quantization": model_spec.get("quantization"),
        "model_sha256": model_spec.get("sha256"),
        "engine_pin": cfg_get("engine.pin_version"),
        "chat_format": model_spec.get("chat_format"),
        "prompt_mode": model_spec.get("prompt_mode"),
        "disable_thinking": model_spec.get("disable_thinking"),
        "sampling": sampled,
        "test_id": test["id"],
        "prompt": test["prompt"],
        "system": test.get("system"),
        "max_tokens": test.get("max_tokens"),
        "response_format": test.get("response_format"),
        "checks": test.get("checks"),
        "refusal_policy": test.get("refusal_policy", "neutral"),
        "scoring_version": SCORING_VERSION,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
class SessionState:
    """Resume store: one record per (model, test), plus a run history."""

    SCHEMA = 1

    def __init__(self, path):
        self.path = Path(path)
        self.raw_jsonl = self.path.parent / cfg_get("resume.raw_log_file",
                                                    "raw_responses.jsonl")
        loaded = read_json_safe(self.path)
        if isinstance(loaded, dict) and loaded.get("schema") == self.SCHEMA:
            self.data = loaded
        else:
            self.data = {
                "schema": self.SCHEMA,
                "created_utc": utc_now(),
                "updated_utc": utc_now(),
                "records": {},
                "run_history": [],
            }
        self.data.setdefault("history", [])
        self.data.setdefault("run_history", [])
        self.data.setdefault("restored_records", 0)
        self.history_jsonl = self.path.parent / "superseded_records.jsonl"
        self.on_save = []          # checkpoint mirrors register here
        self._dirty = False

    @staticmethod
    def record_key(model_key, test_id):
        return "{}::{}".format(model_key, test_id)

    def save(self):
        """Persist locally, then notify every registered checkpoint mirror.

        A failing mirror must never lose a locally saved record, so hook errors
        are logged and swallowed instead of propagating.
        """
        self.data["updated_utc"] = utc_now()
        atomic_write_json(self.path, self.data)
        self._dirty = False
        for hook in list(self.on_save):
            try:
                hook()
            except Exception as exc:  # noqa: BLE001 - mirror is best effort
                logging.getLogger("bench").warning(
                    "checkpoint mirror failed (%s): %s", getattr(hook, "__name__", hook),
                    str(exc)[:200])

    def get(self, model_key, test_id):
        return self.data["records"].get(self.record_key(model_key, test_id))

    def is_complete(self, model_key, test_id, fingerprint=None):
        """True when a usable record exists and still matches the fingerprint."""
        record = self.get(model_key, test_id)
        if not record:
            return False
        if record.get("_void"):
            return False
        if fingerprint is not None and cfg_get("resume.invalidate_on_settings_change", True):
            return record.get("settings_fingerprint") == fingerprint
        return True

    def put(self, record, *, void_previous=False):
        """Store a record. A previous value is archived first, never dropped."""
        key = self.record_key(record["model_key"], record["test_id"])
        previous = self.data["records"].get(key)
        if previous:
            reason = ("retry" if previous.get("settings_fingerprint") ==
                      record.get("settings_fingerprint") else "settings_changed")
            archived = dict(previous)
            archived["_archived_utc"] = utc_now()
            archived["_archived_reason"] = reason
            self.data.setdefault("history", []).append(archived)
            keep = int(cfg_get("checkpoint.history_keep", 200))
            if keep > 0 and len(self.data["history"]) > keep:
                self.data["history"] = self.data["history"][-keep:]
            append_jsonl(self.history_jsonl, archived)
            if reason == "settings_changed":
                record["superseded_fingerprint"] = previous.get("settings_fingerprint")
            record["replace_count"] = int(previous.get("replace_count", 0)) + 1
        self.data["records"][key] = record
        self._dirty = True
        self.save()
        append_jsonl(self.raw_jsonl, record)
        return record

    def mark_stale(self, model_key):
        """Flag every record of a model as superseded (used after a config change)."""
        changed = 0
        for key, record in self.data["records"].items():
            if record.get("model_key") == model_key:
                record["_void"] = True
                changed += 1
        if changed:
            self.save()
        return changed

    def records_for(self, model_key=None):
        values = list(self.data["records"].values())
        if model_key:
            values = [r for r in values if r.get("model_key") == model_key]
        return [r for r in values if not r.get("_void")]

    def completed_pairs(self):
        return {k for k, v in self.data["records"].items() if not v.get("_void")}

    def merge_from(self, other, source="external"):
        """Union another state document (typically a Drive checkpoint) into this one.

        Newer records win, older ones are archived into history, and nothing is
        deleted. Safe to call repeatedly.
        """
        summary = {"source": source, "added": 0, "updated": 0, "kept_local": 0,
                   "skipped": 0}
        if not isinstance(other, dict):
            summary["skipped"] = 1
            return summary
        incoming_records = other.get("records") or {}
        if not isinstance(incoming_records, dict):
            return summary
        for key, incoming in incoming_records.items():
            if not isinstance(incoming, dict) or "test_id" not in incoming:
                summary["skipped"] += 1
                continue
            current = self.data["records"].get(key)
            if current is None:
                self.data["records"][key] = incoming
                summary["added"] += 1
                continue
            incoming_stamp = str(incoming.get("timestamp_utc") or "")
            current_stamp = str(current.get("timestamp_utc") or "")
            if incoming_stamp > current_stamp:
                archived = dict(current)
                archived["_archived_utc"] = utc_now()
                archived["_archived_reason"] = "restore:" + source
                self.data["history"].append(archived)
                self.data["records"][key] = incoming
                summary["updated"] += 1
            else:
                summary["kept_local"] += 1
        for entry in other.get("history") or []:
            if isinstance(entry, dict):
                self.data["history"].append(entry)
        for entry in other.get("run_history") or []:
            if entry not in self.data["run_history"]:
                self.data["run_history"].append(entry)
        keep = int(cfg_get("checkpoint.history_keep", 200))
        if keep > 0 and len(self.data["history"]) > keep:
            self.data["history"] = self.data["history"][-keep:]
        self.data["restored_records"] = int(self.data.get("restored_records", 0)) + \
            summary["added"] + summary["updated"]
        if summary["added"] or summary["updated"]:
            self.save()
        return summary

    def records_digest(self):
        """Short stable digest of (key, score, timestamp) - used to prove a restore."""
        digest = hashlib.sha256()
        for key in sorted(self.data["records"]):
            record = self.data["records"][key]
            digest.update(key.encode("utf-8"))
            digest.update(str(record.get("score")).encode("utf-8"))
            digest.update(str(record.get("timestamp_utc")).encode("utf-8"))
        return digest.hexdigest()[:16]

    def add_run(self, run_entry):
        self.data.setdefault("run_history", []).append(run_entry)
        self.save()

    def summary(self):
        records = self.records_for()
        return {
            "state_file": str(self.path),
            "records": len(records),
            "models": sorted({r.get("model_key") for r in records}),
            "errors": sum(1 for r in records if r.get("error")),
            "updated_utc": self.data.get("updated_utc"),
        }


STATE_PATH = RESULTS_DIR / cfg_get("resume.state_file", "session_state.json")
LOCK_PATH = RESULTS_DIR / cfg_get("resume.lock_file", ".run.lock")
STATE = SessionState(STATE_PATH)
LOG.info("state: %s (%s)", STATE_PATH.name, STATE.summary()["records"])
