# =============================================================================
# CELL 13 - Optional Google Drive backup
# -----------------------------------------------------------------------------
# When enabled it copies exports and logs to Drive. Model files are stored
# there only when the application cache option is explicitly enabled.
# =============================================================================

import shutil

DRIVE_BACKUP = {"mounted": False, "path": None, "copied": [], "error": None}


def mount_drive(force=False):
    """Mount Google Drive once. Returns True when the mount path is writable."""
    if not (force or cfg_get("drive_backup.enabled", False)):
        return False
    target = Path(str(cfg_get("drive_backup.mount_path", "/content/drive/MyDrive/colab_llm_bench")))
    if target.is_dir():
        DRIVE_BACKUP.update({"mounted": True, "path": str(target)})
        return True
    if not force and DRIVE_BACKUP.get("error"):
        LOG.info("Skipping another Drive authorization attempt after the earlier failure.")
        return False
    if not IN_COLAB:
        DRIVE_BACKUP["error"] = "not running in Colab; Drive mount unavailable"
        LOG.warning(DRIVE_BACKUP["error"])
        return False
    try:
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive")
        if not Path("/content/drive/MyDrive").is_dir():
            raise RuntimeError("Drive mount reported success but /content/drive/MyDrive "
                               "is missing")
        target.mkdir(parents=True, exist_ok=True)
        DRIVE_BACKUP.update({"mounted": True, "path": str(target)})
        LOG.info("Drive mounted at %s", target)
        return True
    except Exception as exc:  # noqa: BLE001 - mounting is optional by design
        DRIVE_BACKUP["error"] = "{}: {}".format(type(exc).__name__, exc)
        LOG.warning("Drive mount failed: %s", DRIVE_BACKUP["error"])
        return False


def backup_to_drive(paths=None, force=False):
    """Copy result artefacts to Drive. Returns the list of copied files."""
    if not (force or cfg_get("drive_backup.enabled", False)):
        LOG.info("Drive backup disabled (drive_backup.enabled=false)")
        return []
    if not mount_drive(force=force):
        return []
    target = Path(DRIVE_BACKUP["path"])
    candidates = []
    if paths:
        candidates.extend(Path(p) for p in paths)
    else:
        candidates.extend(sorted(RESULTS_DIR.glob("*.csv")))
        candidates.extend(sorted(RESULTS_DIR.glob("*.json")))
        candidates.append(Path(LOG_FILE))
        candidates.append(STATE.path)
    copied = []
    for source in candidates:
        source = Path(source)
        if not source.is_file():
            continue
        try:
            destination = target / source.name
            shutil.copy2(str(source), str(destination))
            copied.append(str(destination))
        except OSError as exc:
            LOG.warning("could not copy %s: %s", source, exc)
    DRIVE_BACKUP["copied"] = copied
    LOG.info("Drive backup: %s file(s) -> %s", len(copied), target)
    return copied


# =============================================================================
# Persistent checkpoints (survives a full Colab runtime reset)
# -----------------------------------------------------------------------------
# /content is ephemeral: when Colab recycles the runtime it is wiped. The state
# file is therefore mirrored to Google Drive after tests, after each model, and
# at export time; on start the Drive copy is merged back before any new test
# runs. Merging is a union by (model, test) with the newest record winning, so
# restoring twice is harmless and nothing is ever deleted.
# =============================================================================

import time

CHECKPOINT = {
    "enabled": bool(cfg_get("checkpoint.enabled", True)),
    "dir": None,
    "mounted": False,
    "last_mirror_utc": None,
    "last_mirror_monotonic": None,
    "mirrored_files": [],
    "restored": None,
    "writable": False,
    "error": None,
}


def drive_root():
    return Path(str(cfg_get("drive_backup.mount_path",
                            "/content/drive/MyDrive/colab_llm_bench")))


def drive_available():
    """True when the Drive mount path really exists (not just configured)."""
    if DRIVE_BACKUP.get("mounted"):
        return True
    return drive_root().is_dir()


def checkpoint_dir(create=True):
    if not CHECKPOINT["enabled"]:
        return None
    target = drive_root() / str(cfg_get("checkpoint.dir_name", "checkpoints"))
    if create and drive_available():
        target.mkdir(parents=True, exist_ok=True)
        CHECKPOINT["dir"] = str(target)
    return target


def _copy_atomic(source, destination):
    """Copy through a temp file so a killed runtime leaves no half-written file."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(destination.name + ".part")
    shutil.copy2(str(source), str(staging))
    os.replace(str(staging), str(destination))
    return destination


def mirror_state_to_drive(force=False):
    """Mirror state + raw log + newest exports into the Drive checkpoint dir."""
    if not CHECKPOINT["enabled"]:
        return {"ok": False, "reason": "checkpointing disabled"}
    if not drive_available():
        CHECKPOINT["error"] = "Google Drive is not mounted"
        return {"ok": False, "reason": "drive_unavailable"}
    interval = float(cfg_get("checkpoint.mirror_interval_seconds", 5))
    now = time.monotonic()
    last = CHECKPOINT.get("last_mirror_monotonic")
    if not force and last is not None and (now - last) < interval:
        return {"ok": True, "throttled": True}

    target = checkpoint_dir()
    if target is None:
        return {"ok": False, "reason": "no checkpoint directory"}
    copied = []
    for source in (STATE.path, STATE.raw_jsonl, STATE.history_jsonl):
        try:
            if Path(source).is_file():
                copied.append(str(_copy_atomic(source, target / Path(source).name)))
        except OSError as exc:
            LOG.warning("checkpoint copy failed for %s: %s", source, exc)
    for pattern in ("*.csv", "*.json"):
        for export_file in sorted(RESULTS_DIR.glob(pattern)):
            if export_file.is_file():
                try:
                    copied.append(str(_copy_atomic(export_file, target / export_file.name)))
                except OSError as exc:
                    LOG.warning("checkpoint copy failed for %s: %s", export_file, exc)

    CHECKPOINT.update({"last_mirror_utc": utc_now(),
                       "last_mirror_monotonic": now,
                       "mirrored_files": copied,
                       "error": None})
    LOG.debug("checkpoint mirrored %s file(s) -> %s", len(copied), target)
    return {"ok": True, "files": copied, "dir": str(target),
            "records": len(STATE.records_for())}


def restore_state_from_drive():
    """Merge the Drive checkpoint into the local state before running anything."""
    result = {"restored": 0, "added": 0, "updated": 0, "kept_local": 0,
              "reason": None, "digest": None}
    if not CHECKPOINT["enabled"]:
        result["reason"] = "checkpointing disabled"
        return result
    if not bool(cfg_get("checkpoint.restore_on_start", True)):
        result["reason"] = "restore_on_start disabled"
        return result
    if not drive_available():
        result["reason"] = "drive_unavailable"
        return result
    remote_state = checkpoint_dir(create=False)
    if remote_state is None:
        result["reason"] = "no checkpoint dir"
        return result
    remote_file = remote_state / str(cfg_get("resume.state_file", "session_state.json"))
    incoming = read_json_safe(remote_file)
    if not isinstance(incoming, dict) or not incoming.get("records"):
        result["reason"] = "no checkpoint state found"
        return result

    merged = STATE.merge_from(incoming, source="drive_checkpoint")
    result.update({"added": merged.get("added", 0),
                   "updated": merged.get("updated", 0),
                   "kept_local": merged.get("kept_local", 0),
                   "restored": merged.get("added", 0) + merged.get("updated", 0),
                   "digest": STATE.records_digest(),
                   "records_total": len(STATE.records_for())})
    CHECKPOINT["restored"] = result
    LOG.info("restored from Drive checkpoint: +%s new, %s newer, %s kept local "
             "(records now %s, digest %s)", result["added"], result["updated"],
             result["kept_local"], result["records_total"], result["digest"])
    return result


def register_checkpoint_hook():
    """Mirror after every saved test, and on every per-model flush."""
    if mirror_state_to_drive in STATE.on_save:
        return False
    STATE.on_save.append(mirror_state_to_drive)
    hooks = globals().get("CHECKPOINT_HOOKS")
    if isinstance(hooks, list) and mirror_state_to_drive not in hooks:
        hooks.append(mirror_state_to_drive)
    LOG.info("checkpoint mirror registered (after every saved test, every model, every export)")
    return True


def checkpoint_writable_probe():
    """Write and remove a probe file to prove the checkpoint dir is usable."""
    if not CHECKPOINT["enabled"]:
        return {"ok": False, "reason": "disabled"}
    if not drive_available():
        return {"ok": False, "reason": "drive_unavailable"}
    target = checkpoint_dir()
    if target is None:
        return {"ok": False, "reason": "no directory"}
    probe = target / ".write_probe"
    try:
        probe.write_text(utc_now(), encoding="utf-8")
        content = probe.read_text(encoding="utf-8")
        probe.unlink()
        CHECKPOINT["writable"] = bool(content)
        return {"ok": bool(content), "path": str(target)}
    except OSError as exc:
        CHECKPOINT["writable"] = False
        CHECKPOINT["error"] = "{}: {}".format(type(exc).__name__, exc)
        return {"ok": False, "reason": CHECKPOINT["error"]}


def prepare_checkpoints():
    """Mount -> restore -> register -> probe. Called before any benchmark run."""
    status = {"enabled": CHECKPOINT["enabled"], "mounted": False, "restore": None,
              "writable": False, "dir": None, "errors": []}
    if not CHECKPOINT["enabled"]:
        LOG.warning("persistent checkpoints disabled (checkpoint.enabled=false)")
        return status

    # Honour drive_backup.enabled (no surprise auth prompt) but accept a Drive
    # that is already mounted from an earlier cell or an earlier session.
    mounted = mount_drive()
    status["mounted"] = bool(mounted or drive_available())
    if not status["mounted"]:
        status["errors"].append(DRIVE_BACKUP.get("error") or "Drive not mounted")
        LOG.warning("persistent checkpoints unavailable: %s. Results still save "
                    "locally in %s but will be lost if the runtime resets.",
                    status["errors"][-1], RESULTS_DIR)
        return status

    status["restore"] = restore_state_from_drive()
    register_checkpoint_hook()
    probe = checkpoint_writable_probe()
    status["writable"] = bool(probe.get("ok"))
    if not status["writable"]:
        status["errors"].append(probe.get("reason", "checkpoint dir not writable"))
    status["dir"] = probe.get("path") or CHECKPOINT.get("dir")
    mirror_state_to_drive(force=True)
    return status
