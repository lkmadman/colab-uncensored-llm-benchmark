# =============================================================================
# CELL 02 - Environment detection
# -----------------------------------------------------------------------------
# Records everything needed to reproduce a run later: OS, Python, Colab/GPU
# identity, RAM and free disk. Nothing here changes the environment.
# =============================================================================

import platform
import shutil
import subprocess
import time
from importlib import metadata as importlib_metadata

RUN_ID = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def run_command(argv, timeout=30):
    """Run a shell command and return (returncode, stdout, stderr)."""
    try:
        completed = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
            text=True,
        )
        return completed.returncode, completed.stdout.strip(), completed.stderr.strip()
    except FileNotFoundError:
        return 127, "", "command not found: {}".format(argv[0])
    except subprocess.TimeoutExpired:
        return 124, "", "timeout after {}s".format(timeout)


def package_version(name):
    try:
        return importlib_metadata.version(name)
    except Exception:  # noqa: BLE001 - missing package is a normal answer
        return None


def detect_colab():
    in_colab = False
    try:
        import google.colab  # noqa: F401

        in_colab = True
    except Exception:  # noqa: BLE001
        in_colab = "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ
    release = os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU")
    return in_colab, release


def total_ram_gb():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024 ** 2, 2)
    except OSError:
        pass
    return None


def disk_free_gb(path):
    try:
        return round(shutil.disk_usage(str(path)).free / 1024 ** 3, 2)
    except OSError:
        return None


IN_COLAB, COLAB_RELEASE = detect_colab()

ENV = {
    "run_id": RUN_ID,
    "project": PROJECT_NAME,
    "project_root": str(PROJECT_ROOT),
    "colab": IN_COLAB,
    "colab_release": COLAB_RELEASE,
    "python": sys.version.split()[0],
    "python_impl": platform.python_implementation(),
    "platform": platform.platform(),
    "machine": platform.machine(),
    "cpu_count": os.cpu_count(),
    "ram_total_gb": total_ram_gb(),
    "disk_free_gb_project": disk_free_gb(PROJECT_ROOT),
    "disk_free_gb_content": disk_free_gb("/content") if os.path.isdir("/content") else None,
    "hf_home": os.environ.get("HF_HOME"),
    "packages": {
        name: package_version(name)
        for name in (
            "llama-cpp-python",
            "huggingface_hub",
            "numpy",
            "pandas",
            "torch",
            "psutil",
        )
    },
    "utc_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}

LOG.info("Environment")
LOG.info("  colab=%s release=%s python=%s", IN_COLAB, COLAB_RELEASE, ENV["python"])
LOG.info("  platform=%s", ENV["platform"])
LOG.info("  cpu=%s ram=%sGB", ENV["cpu_count"], ENV["ram_total_gb"])
LOG.info("  disk free: project=%sGB content=%sGB",
         ENV["disk_free_gb_project"], ENV["disk_free_gb_content"])
LOG.info("  llama-cpp-python=%s hf_hub=%s",
         ENV["packages"]["llama-cpp-python"], ENV["packages"]["huggingface_hub"])

if not IN_COLAB:
    LOG.warning("Not running inside Google Colab. GPU steps will fail unless this is "
                "a Linux box with an NVIDIA GPU; the rest of the pipeline stays usable.")
