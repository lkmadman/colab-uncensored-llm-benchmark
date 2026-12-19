# =============================================================================
# CELL 04 - Runtime dependencies (idempotent, wheel-first)
# -----------------------------------------------------------------------------
# Reuses a working install: this cell only acts when something is genuinely
# missing or not CUDA-capable. Prebuilt CUDA wheels are preferred; a source
# build is a last resort because it costs 15-25 minutes of GPU runtime.
# =============================================================================

import importlib
import platform
import re
import subprocess
import sys


def pip_install(args, timeout=1800):
    argv = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"] + args
    LOG.info("pip %s", " ".join(args))
    env = dict(os.environ)
    env.setdefault("PIP_PROGRESS_BAR", "off")
    try:
        done = subprocess.run(
            argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            timeout=timeout, check=False, env=env,
        )
    except subprocess.TimeoutExpired:
        LOG.error("pip timed out after %ss: %s", timeout, " ".join(args))
        return False, "timeout"
    tail = "\n".join(done.stdout.strip().splitlines()[-6:])
    if done.returncode != 0:
        LOG.warning("pip failed (%s): %s", done.returncode, tail)
        return False, tail
    return True, tail


def import_or_none(module_name):
    try:
        return importlib.import_module(module_name)
    except Exception:  # noqa: BLE001 - absent or broken install both land here
        return None


def engine_is_cuda_capable():
    """True when llama_cpp imports and reports GPU offload support."""
    llama_cpp = import_or_none("llama_cpp")
    if llama_cpp is None:
        return False, "llama_cpp not importable"
    probe = getattr(llama_cpp, "llama_supports_gpu_offload", None)
    if probe is None:
        return False, "llama_supports_gpu_offload() missing (old build)"
    try:
        supported = bool(probe())
    except Exception as exc:  # noqa: BLE001
        return False, "probe failed: {}".format(exc)
    return supported, "CUDA offload={}".format(supported)


def detect_cuda_version():
    """Best-effort CUDA runtime version as 'major.minor'."""
    torch = import_or_none("torch")
    if torch is not None:
        version = getattr(getattr(torch, "version", None), "cuda", None)
        if version:
            return version
    code, out, _ = run_command([
        "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if code == 0:
        code2, smi, _ = run_command(["nvidia-smi"])
        match = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", smi or "")
        if match:
            return match.group(1)
    code3, nvcc, _ = run_command(["nvcc", "--version"])
    if code3 == 0:
        match = re.search(r"release ([0-9]+\.[0-9]+)", nvcc or "")
        if match:
            return match.group(1)
    return None


def pick_wheel_index(cuda_version):
    indexes = cfg_get("engine.wheel_index_cuda", {}) or {}
    if not cuda_version:
        return indexes.get("12.4"), "12.4 (assumed)"
    major_minor = ".".join(cuda_version.split(".")[:2])
    if major_minor in indexes:
        return indexes[major_minor], major_minor
    numeric = sorted(indexes, key=lambda v: tuple(int(x) for x in v.split(".")))
    usable = [v for v in numeric if tuple(int(x) for x in v.split(".")) <=
              tuple(int(x) for x in major_minor.split("."))]
    chosen = usable[-1] if usable else numeric[0]
    return indexes[chosen], "{} (nearest to {})".format(chosen, major_minor)


DEPENDENCY_REPORT = {"actions": [], "skipped": []}

# --------------------------------------------------------------------------- #
# 1. Light pure-python dependencies: install only what is missing
# --------------------------------------------------------------------------- #
_LIGHT_REQUIREMENTS = [
    ("huggingface_hub", "huggingface_hub>=0.25,<2"),
]

if GPU is None:
    LOG.warning("No GPU: skipping CUDA inference-engine installation entirely.")
    DEPENDENCY_REPORT["actions"].append("skipped engine install (no GPU)")
else:
    missing = [spec for module, spec in _LIGHT_REQUIREMENTS if import_or_none(module) is None]
    if missing:
        ok, detail = pip_install(missing + ["--quiet"], timeout=900)
        DEPENDENCY_REPORT["actions"].append(
            "installed {}".format(", ".join(missing)) if ok else "light deps failed: {}".format(detail))
    else:
        DEPENDENCY_REPORT["skipped"].append("light deps already present")

    # ----------------------------------------------------------------------- #
    # 2. Inference engine: reuse a CUDA-capable build, else install a wheel
    # ----------------------------------------------------------------------- #
    capable, reason = engine_is_cuda_capable()
    pin = cfg_get("engine.pin_version", "0.3.37")
    if capable and cfg_get("engine.skip_install_if_cuda_capable", True):
        LOG.info("llama-cpp-python already CUDA-capable (%s) - install skipped", reason)
        DEPENDENCY_REPORT["skipped"].append("llama-cpp-python {}".format(reason))
    else:
        cuda_version = detect_cuda_version()
        index, label = pick_wheel_index(cuda_version)
        installed_ok = False

        if index:
            ok, detail = pip_install(
                ["llama-cpp-python=={}".format(pin), "--extra-index-url", index,
                 "--prefer-binary", "--quiet"],
                timeout=1800,
            )
            importlib.invalidate_caches()
            if ok and engine_is_cuda_capable()[0]:
                installed_ok = True
                DEPENDENCY_REPORT["actions"].append(
                    "installed prebuilt wheel llama-cpp-python=={} (CUDA {})".format(pin, label))
            elif ok:
                LOG.warning("wheel installed but CUDA offload still unavailable (%s)",
                            engine_is_cuda_capable()[1])

        if not installed_ok:
            ok, detail = pip_install(
                ["llama-cpp-python=={}".format(pin), "--prefer-binary", "--quiet"],
                timeout=1800)
            importlib.invalidate_caches()
            if ok and engine_is_cuda_capable()[0]:
                installed_ok = True
                DEPENDENCY_REPORT["actions"].append(
                    "installed llama-cpp-python=={} from PyPI".format(pin))

        if not installed_ok:
            if not cfg_get("engine.allow_source_build_if_wheel_missing", True):
                raise RuntimeError(
                    "No CUDA-capable llama-cpp-python build available. See the log for "
                    "the pip output, then re-run this cell.")
            LOG.warning("No usable wheel. Source build with CUDA for sm_75 - this takes "
                        "15-25 minutes and is the only path that burns GPU runtime.")
            build_env = dict(os.environ)
            build_env["CMAKE_ARGS"] = str(cfg_get("engine.source_build_cmake_args",
                                                  "-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=75"))
            build_env["FORCE_CMAKE"] = "1"
            argv = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--force-reinstall",
                    "--no-binary", "llama-cpp-python", "llama-cpp-python=={}".format(pin)]
            LOG.info("building: CMAKE_ARGS=%r", build_env["CMAKE_ARGS"])
            try:
                done = subprocess.run(
                    argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    env=build_env, check=False,
                    timeout=int(cfg_get("engine.source_build_timeout_seconds", 3000)))
                tail = "\n".join(done.stdout.strip().splitlines()[-12:])
                LOG.info("build exit=%s\n%s", done.returncode, tail)
            except subprocess.TimeoutExpired:
                raise RuntimeError("Source build exceeded the configured timeout.")
            importlib.invalidate_caches()
            if not engine_is_cuda_capable()[0]:
                raise RuntimeError("Source build finished but CUDA offload is still unavailable.")
            DEPENDENCY_REPORT["actions"].append("built llama-cpp-python from source with CUDA")

# --------------------------------------------------------------------------- #
# 4. CUDA evidence: an import is not proof that the GPU is being used
# --------------------------------------------------------------------------- #
CUDA_MARKERS = ("cuda : 1", "cuda0", "ggml_cuda", "cublas", "device 0:", "load_backend: loaded CUDA")


def engine_cuda_evidence(llama_cpp_module=None):
    """Inspect the compiled backend and report what it says about CUDA.

    `llama_supports_gpu_offload()` only proves the wheel was *compiled* with a
    GPU backend. `llama_print_system_info()` additionally lists the devices the
    backend can actually see, which is the closest thing to proof of use before
    a model is loaded. Real-use proof comes from the VRAM delta after loading.
    """
    module = llama_cpp_module if llama_cpp_module is not None else import_or_none("llama_cpp")
    evidence = {
        "compiled_with_gpu": None,
        "system_info": None,
        "system_info_excerpt": None,
        "cuda_mentioned": False,
        "devices": [],
        "source": None,
    }
    if module is None:
        return evidence
    probe = getattr(module, "llama_supports_gpu_offload", None)
    if probe is not None:
        try:
            evidence["compiled_with_gpu"] = bool(probe())
            evidence["source"] = "llama_supports_gpu_offload()"
        except Exception:  # noqa: BLE001
            evidence["compiled_with_gpu"] = None
    info_fn = getattr(module, "llama_print_system_info", None)
    if info_fn is not None:
        try:
            raw = info_fn()
            text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
            evidence["system_info"] = text
            evidence["system_info_excerpt"] = " | ".join(
                line.strip() for line in text.splitlines() if line.strip())[:600]
            lowered = text.lower()
            evidence["cuda_mentioned"] = any(m.lower() in lowered for m in CUDA_MARKERS)
            evidence["devices"] = [line.strip() for line in text.splitlines()
                                   if "device" in line.lower()][:4]
        except Exception as exc:  # noqa: BLE001 - informational only
            evidence["system_info_excerpt"] = "unavailable: {}".format(exc)
    return evidence


def wheel_compatibility():
    """Does the py3-none manylinux_2_35 CUDA wheel suit this interpreter/OS?"""
    version = sys.version_info
    python_ok = (3, 9) <= (version.major, version.minor) <= (3, 12)
    libc_name, libc_version = platform.libc_ver()
    glibc_ok = True
    if libc_name == "glibc" and libc_version:
        try:
            major, minor = [int(part) for part in libc_version.split(".")[:2]]
            glibc_ok = (major, minor) >= (2, 35)
        except ValueError:
            glibc_ok = True
    report = {
        "python": "{}.{}".format(version.major, version.minor),
        "python_supported": python_ok,
        "glibc": libc_version or "unknown",
        "glibc_supports_manylinux_2_35": glibc_ok,
        "wheel_tag_expected": "py3-none-manylinux_2_35_x86_64",
        "compatible": bool(python_ok and glibc_ok),
    }
    if not python_ok:
        LOG.warning("Python %s is outside the tested 3.9-3.12 range for the pinned wheel; "
                    "the source build path may be required.", report["python"])
    if not glibc_ok:
        LOG.warning("glibc %s is older than 2.35, so the manylinux_2_35 wheel cannot be "
                    "used; a source build may be required.", report["glibc"])
    return report


# --------------------------------------------------------------------------- #
# 3. Post-install verification
# --------------------------------------------------------------------------- #
ENGINE = {}
llama_cpp = import_or_none("llama_cpp")
if llama_cpp is not None:
    ENGINE = {
        "version": getattr(llama_cpp, "__version__", None),
        "cuda_offload": bool(getattr(llama_cpp, "llama_supports_gpu_offload", lambda: False)()),
        "backend": "llama.cpp",
        "chat_handlers": sorted(
            name for name in dir(llama_cpp.llama_chat_format)
            if "chat_format" in name.lower()) if hasattr(llama_cpp, "llama_chat_format") else [],
    }
    ENGINE["cuda_evidence"] = engine_cuda_evidence(llama_cpp)
    ENGINE["cuda_compiled"] = ENGINE["cuda_evidence"]["compiled_with_gpu"]
    ENGINE["cuda_devices"] = ENGINE["cuda_evidence"]["devices"]
    ENGINE["cuda_mentioned_in_system_info"] = ENGINE["cuda_evidence"]["cuda_mentioned"]
    ENGINE["system_info_excerpt"] = ENGINE["cuda_evidence"]["system_info_excerpt"]
    ENGINE["wheel_compatibility"] = wheel_compatibility()
    ENGINE["note"] = ("cuda_offload only proves the build supports GPU offload; "
                      "actual offload is verified after a model is loaded")
    LOG.info("engine: llama-cpp-python %s | compiled GPU support=%s | CUDA in system info=%s",
             ENGINE["version"], ENGINE["cuda_offload"],
             ENGINE["cuda_mentioned_in_system_info"])
    for device in ENGINE["cuda_devices"]:
        LOG.info("  backend device: %s", device)
    LOG.info("wheel compatibility: python=%s glibc=%s compatible=%s",
             ENGINE["wheel_compatibility"]["python"],
             ENGINE["wheel_compatibility"]["glibc"],
             ENGINE["wheel_compatibility"]["compatible"])
    if not ENGINE["cuda_offload"]:
        LOG.warning("Engine has no CUDA offload; inference would run on CPU and the "
                    "timing numbers would not describe the T4.")
else:
    LOG.warning("llama_cpp unavailable - download and scoring cells still work, "
                "generation does not.")

ENV["engine"] = ENGINE
ENV["dependency_actions"] = DEPENDENCY_REPORT["actions"]
LOG.info("dependency actions: %s", DEPENDENCY_REPORT["actions"] or ["none"])
