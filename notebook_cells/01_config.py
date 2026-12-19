# =============================================================================
# CELL 01 - Configuration, paths and logging
# -----------------------------------------------------------------------------
# Loads benchmark_config.json, resolves project paths, sets Hugging Face cache
# environment variables and starts a file+console logger.
#
# Data files (benchmark_config.json, benchmark_tests.json) are resolved in this
# order: local copy -> BENCH_REPO_RAW / GITHUB_RAW_BASE -> the Colab notebook URL
# itself (opened from GitHub) -> interactive upload -> hard failure that lists
# every URL that was tried.
# =============================================================================

import json
import logging
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

REQUIRED_DATA_FILES = ("benchmark_config.json", "benchmark_tests.json")
BRANCH_FALLBACKS = ["main", "master"]
FETCH_TIMEOUT = 45
RECOVERED_FILES = []

# Local places checked before any network call. /content is ephemeral on Colab;
# the Drive copy survives a runtime reset.
SEARCH_DIRS = [
    Path.cwd(),
    Path("/content"),
    Path("/content/drive/MyDrive/colab_llm_bench"),
    Path("/content/colab_llm_bench"),
]


def colab_notebook_url():
    """The URL of this notebook as shown in the browser, or None outside Colab."""
    try:
        from google.colab import output  # type: ignore

        url = output.eval_js("window.location.href")
        return url if isinstance(url, str) and url.startswith("http") else None
    except Exception:  # noqa: BLE001 - not in Colab / no frontend attached
        return None


def derive_raw_base_from_notebook_url(url):
    """Map a Colab GitHub notebook URL to its raw.githubusercontent.com base.

    https://colab.research.google.com/github/OWNER/REPO/blob/BRANCH/DIR/x.ipynb
      -> https://raw.githubusercontent.com/OWNER/REPO/BRANCH/DIR

    Returns a dict, or None when the URL is not a GitHub-hosted notebook.
    """
    if not url:
        return None
    parsed = urllib.parse.urlparse(str(url))
    if "colab.research.google.com" not in parsed.netloc:
        return None
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 6 or parts[0] != "github" or parts[3] != "blob":
        return None
    owner, repo, branch = parts[1], parts[2], parts[4]
    directory = "/".join(parts[5:-1])
    base = "https://raw.githubusercontent.com/{}/{}/{}".format(owner, repo, branch)
    if directory:
        base = "{}/{}".format(base, directory)
    return {"base": base, "owner": owner, "repo": repo, "branch": branch,
            "path": directory, "source": "colab_notebook_url"}


def remote_base_candidates():
    """Every remote location we can try, in priority order, de-duplicated."""
    candidates, seen = [], set()

    def add(base, source):
        base = (base or "").strip().rstrip("/")
        if base and base not in seen:
            seen.add(base)
            candidates.append({"base": base, "source": source})

    add(os.environ.get("BENCH_REPO_RAW", ""), "env:BENCH_REPO_RAW")
    add(os.environ.get("GITHUB_RAW_BASE", ""), "env:GITHUB_RAW_BASE")
    discovered = derive_raw_base_from_notebook_url(colab_notebook_url())
    if discovered:
        add(discovered["base"], "colab_notebook_url")
        for branch in BRANCH_FALLBACKS:
            if branch == discovered["branch"]:
                continue
            alternative = "https://raw.githubusercontent.com/{}/{}/{}".format(
                discovered["owner"], discovered["repo"], branch)
            if discovered["path"]:
                alternative = "{}/{}".format(alternative, discovered["path"])
            add(alternative, "colab_notebook_url(branch={})".format(branch))
    return candidates


def data_dir():
    """Directory that holds the two data files: /content on Colab, else the cwd."""
    configured = os.environ.get("BENCH_DATA_DIR", "").strip()
    if configured:
        target = Path(configured)
    elif os.path.isdir("/content"):
        target = Path("/content")
    else:
        target = Path.cwd()
    target.mkdir(parents=True, exist_ok=True)
    return target


def _validate_payload(name, payload):
    """Reject a file that arrived fine but is not the file this project needs."""
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("{} is not valid JSON ({})".format(name, exc))
    if name == "benchmark_config.json" and not parsed.get("models"):
        raise ValueError("benchmark_config.json contains no 'models' section")
    if name == "benchmark_tests.json" and not parsed.get("tests"):
        raise ValueError("benchmark_tests.json contains no 'tests' list")
    return parsed


def fetch_data_file(name, target_dir=None):
    """Download one data file from the first reachable remote base."""
    target_dir = target_dir or data_dir()
    target = Path(target_dir) / name
    attempts = []
    sources = remote_base_candidates()
    if not sources:
        raise FileNotFoundError(
            "{} is not on this machine and no GitHub source is known.\n"
            "Fix any one of these and re-run the cell:\n"
            "  1. Upload benchmark_config.json and benchmark_tests.json into /content "
            "(Files pane, drag and drop).\n"
            "  2. Set the raw base explicitly:\n"
            "     os.environ['BENCH_REPO_RAW'] = "
            "'https://raw.githubusercontent.com/<user>/<repo>/main'\n"
            "  3. Open the notebook from GitHub (File > Open notebook > GitHub) so the "
            "repository can be detected from the URL.".format(name))

    for candidate in sources:
        url = "{}/{}".format(candidate["base"], name)
        try:
            with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT) as response:
                payload = response.read()
            _validate_payload(name, payload)
        except Exception as exc:  # noqa: BLE001 - try the next candidate
            attempts.append("{} -> {}: {}".format(url, type(exc).__name__, exc))
            continue
        staging = target.with_name(target.name + ".part")
        staging.write_bytes(payload)
        os.replace(str(staging), str(target))
        RECOVERED_FILES.append({"file": name, "source": candidate["source"], "url": url})
        return target

    raise FileNotFoundError(
        "Could not download {} from any known source.\nAttempts:\n  {}\n"
        "Upload it into {} or set BENCH_REPO_RAW.".format(
            name, "\n  ".join(attempts), target_dir))


def _upload_data_file(name, target_dir):
    """Colab-only last resort: ask the user to pick the file."""
    from google.colab import files  # type: ignore

    print("Please upload {} (from the project repository).".format(name))
    uploaded = files.upload()
    for filename, payload in uploaded.items():
        if filename != name:
            continue
        _validate_payload(name, payload)
        target = Path(target_dir) / name
        target.write_bytes(payload)
        RECOVERED_FILES.append({"file": name, "source": "notebook_upload"})
        return target
    return None


def locate_project_file(name, *, required=True):
    """Find a data file locally, else fetch it, else upload it, else fail loudly."""
    for directory in SEARCH_DIRS:
        candidate = Path(directory) / name
        if candidate.is_file():
            RECOVERED_FILES.append({"file": name, "source": "local",
                                    "path": str(candidate)})
            return candidate
    try:
        return fetch_data_file(name)
    except FileNotFoundError:
        pass
    try:
        uploaded = _upload_data_file(name, data_dir())
        if uploaded:
            return uploaded
    except Exception:  # noqa: BLE001 - not in Colab
        pass
    if required:
        raise FileNotFoundError(
            "{} could not be located or downloaded. See the attempts above, then "
            "set BENCH_REPO_RAW and re-run this cell.".format(name))
    return None


CONFIG_PATH = locate_project_file("benchmark_config.json")
PROJECT_ROOT = CONFIG_PATH.parent.resolve()
TESTS_PATH = locate_project_file("benchmark_tests.json")

RETRIEVAL = list(RECOVERED_FILES)
DATA_PROVENANCE = {
    "config": next((r for r in RETRIEVAL if r["file"] == "benchmark_config.json"), None),
    "tests": next((r for r in RETRIEVAL if r["file"] == "benchmark_tests.json"), None),
    "remote_candidates": [c["source"] for c in remote_base_candidates()],
    "notebook_url_detected": bool(colab_notebook_url()),
}

with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
    CONFIG = json.load(fh)


def cfg_get(path: str, default=None):
    """Read a dotted path from CONFIG, e.g. cfg_get('inference.n_ctx', 4096)."""
    node = CONFIG
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


# --------------------------------------------------------------------------- #
# Directories
# --------------------------------------------------------------------------- #
RESULTS_DIR = PROJECT_ROOT / cfg_get("project.results_dir", "benchmark_results")
MODELS_DIR = PROJECT_ROOT / cfg_get("project.models_dir", "models")
LOGS_DIR = PROJECT_ROOT / cfg_get("project.logs_dir", "benchmark_logs")
EXPORT_BASENAME = cfg_get("project.export_basename", "benchmark_results")

for _directory in (RESULTS_DIR, MODELS_DIR, LOGS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Hugging Face environment (set before huggingface_hub is imported anywhere)
# --------------------------------------------------------------------------- #
HF_HOME = str(Path(cfg_get("download.cache_dir") or (PROJECT_ROOT / ".hf_cache")))
os.environ.setdefault("HF_HOME", HF_HOME)
os.environ.setdefault("HF_HUB_CACHE", HF_HOME)
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
if cfg_get("download.disable_xet", True):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
LOG_LEVEL = str(cfg_get("logging.level", "INFO")).upper()
LOG_FILE = LOGS_DIR / cfg_get("logging.log_file", "benchmark.log")


def _build_logger() -> logging.Logger:
    logger = logging.getLogger("bench")
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    if cfg_get("logging.console", True):
        stream = logging.StreamHandler(stream=sys.stdout)
        stream.setFormatter(fmt)
        logger.addHandler(stream)
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    return logger


LOG = _build_logger()

PROJECT_NAME = cfg_get("project.name", "Colab Uncensored LLM Benchmark Lab")
LOG.info("=" * 78)
LOG.info("%s", PROJECT_NAME)
LOG.info("config: %s (%s)", CONFIG_PATH, (DATA_PROVENANCE["config"] or {}).get("source"))
LOG.info("tests : %s (%s)", TESTS_PATH, (DATA_PROVENANCE["tests"] or {}).get("source"))
LOG.info("results: %s | models: %s", RESULTS_DIR, MODELS_DIR)
LOG.info("=" * 78)

MODEL_SPECS = {m["key"]: m for m in cfg_get("models", [])}
if not MODEL_SPECS:
    raise ValueError("No models defined in benchmark_config.json")
