# =============================================================================
# CELL 04 - Runtime dependencies (Python 3.13-safe standalone CUDA llama.cpp)
# -----------------------------------------------------------------------------
# Installs light pure-Python dependencies and provisions a standalone
# CUDA-enabled llama-server binary (prebuilt Linux CUDA release first, with a
# controlled, non-repeating source-build fallback). No Python C++ wheel needed.
# =============================================================================

import hashlib
import importlib
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path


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


def detect_cuda_version():
    """Best-effort CUDA runtime version as 'major.minor'."""
    torch = import_or_none("torch")
    if torch is not None:
        version = getattr(getattr(torch, "version", None), "cuda", None)
        if version:
            return version
    code, _, _ = run_command([
        "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if code == 0:
        _, smi, _ = run_command(["nvidia-smi"])
        match = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", smi or "")
        if match:
            return match.group(1)
    code3, nvcc, _ = run_command(["nvcc", "--version"])
    if code3 == 0:
        match = re.search(r"release ([0-9]+\.[0-9]+)", nvcc or "")
        if match:
            return match.group(1)
    return None


def binary_install_dir():
    rel = cfg_get("engine.install_dir", ".llama_cpp_bin")
    return Path(PROJECT_ROOT) / rel


def _binary_env(binary_dir):
    env = dict(os.environ)
    if binary_dir:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = "{}:{}".format(binary_dir, existing) if existing else str(binary_dir)
    return env


def find_llama_binary():
    """Locate an existing llama-server executable in install_dir or PATH."""
    name = cfg_get("engine.binary_name", "llama-server")
    install_root = binary_install_dir()
    if install_root.is_dir():
        direct = install_root / name
        if direct.is_file():
            return direct
        for candidate in sorted(install_root.rglob(name)):
            if candidate.is_file():
                return candidate
    which = shutil.which(name)
    return Path(which) if which else None


def verify_binary_architecture(binary_path):
    """Verify the executable matches the host OS/CPU architecture."""
    path = Path(binary_path)
    if not path.is_file():
        return False, "binary missing"
    if platform.system() != "Linux":
        return True, "non-Linux host ({})".format(platform.system())
    try:
        header = path.read_bytes()[:20]
    except OSError as exc:
        return False, "cannot read binary header: {}".format(exc)
    if len(header) < 20 or header[:4] != b"\x7fELF":
        return False, "not a valid Linux ELF executable"
    elf_class = header[4]
    if elf_class != 2:
        return False, "expected 64-bit ELF (class=2), got class={}".format(elf_class)
    e_machine = struct.unpack("<H", header[18:20])[0]
    machine = platform.machine().lower()
    expected = 0x3E if machine in ("x86_64", "amd64") else (0xB7 if machine in ("aarch64", "arm64") else None)
    if expected is not None and e_machine != expected:
        return False, "ELF e_machine=0x{:x} does not match host {}".format(e_machine, machine)
    return True, "64-bit ELF matches {}".format(machine)


CUDA_MARKERS = ("cuda", "ggml_cuda", "cublas", "nvidia", "tesla", "device 0:")


def _run_binary_probe(binary_path, args, timeout=20):
    binary_dir = str(Path(binary_path).parent)
    try:
        done = subprocess.run(
            [str(binary_path)] + list(args),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
            env=_binary_env(binary_dir),
        )
        return done.returncode, done.stdout or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)


def verify_llama_binary(binary_path):
    """Verify architecture, executable integrity, driver libs, and CUDA device support."""
    path = Path(binary_path) if binary_path else None
    report = {
        "ok": False,
        "binary_path": str(path) if path else None,
        "binary_dir": str(path.parent) if path else None,
        "version": None,
        "architecture_ok": False,
        "driver_compatible": False,
        "cuda_capable": False,
        "cuda_mentioned_in_system_info": False,
        "devices": [],
        "system_info_excerpt": None,
        "reason": "",
    }
    if path is None or not path.is_file():
        report["reason"] = "llama-server binary not found"
        return report

    if platform.system() == "Linux" and not os.access(path, os.X_OK):
        try:
            path.chmod(path.stat().st_mode | 0o755)
        except OSError:
            pass

    arch_ok, arch_detail = verify_binary_architecture(path)
    report["architecture_ok"] = arch_ok
    if not arch_ok:
        report["reason"] = "architecture check failed: {}".format(arch_detail)
        return report

    if platform.system() == "Linux" and shutil.which("ldd"):
        try:
            ldd_done = subprocess.run(
                ["ldd", str(path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=15, check=False, env=_binary_env(path.parent),
            )
            missing_libs = [
                line.strip() for line in (ldd_done.stdout or "").splitlines()
                if "not found" in line.lower()
            ]
            if missing_libs:
                report["reason"] = "missing shared libraries: {}".format("; ".join(missing_libs[:3]))
                return report
        except (OSError, subprocess.SubprocessError):
            pass

    ver_code, ver_out = _run_binary_probe(path, ["--version"], timeout=15)
    if ver_code != 0:
        report["reason"] = "llama-server --version failed ({}): {}".format(ver_code, ver_out.strip()[:200])
        return report
    ver_lines = [line.strip() for line in ver_out.splitlines() if line.strip()]
    report["version"] = ver_lines[0][:120] if ver_lines else "unknown"
    report["driver_compatible"] = True

    dev_code, dev_out = _run_binary_probe(path, ["--list-devices"], timeout=20)
    if dev_code != 0:
        report["reason"] = "llama-server --list-devices failed ({}): {}".format(dev_code, dev_out.strip()[:200])
        return report

    lines = [line.strip() for line in dev_out.splitlines() if line.strip()]
    report["system_info_excerpt"] = " | ".join(lines)[:600]
    lowered = dev_out.lower()
    report["cuda_mentioned_in_system_info"] = any(marker in lowered for marker in CUDA_MARKERS)
    cuda_devices = [
        line for line in lines
        if "cuda" in line.lower() or "tesla" in line.lower() or "nvidia" in line.lower()
    ]
    report["devices"] = cuda_devices[:4]
    report["cuda_capable"] = bool(cuda_devices) or ("ggml_cuda" in lowered)
    if not report["cuda_capable"]:
        report["reason"] = "no CUDA device reported by --list-devices ({})".format(
            report["system_info_excerpt"] or "empty output")
        return report

    report["ok"] = True
    report["reason"] = "verified CUDA binary ({})".format(report["version"])
    return report


def _parse_ver_tuple(text):
    return tuple(int(part) for part in str(text).split(".")[:2])


def select_cuda_release_asset(release_json, cuda_version, machine=None):
    """Pick the best Linux CUDA tarball from a ggml-org/llama.cpp GitHub release."""
    machine = (machine or platform.machine()).lower()
    arch_tag = "arm64" if machine in ("aarch64", "arm64") else "x64"
    assets = release_json.get("assets") or []
    candidates = []
    pattern = re.compile(r"bin-ubuntu-cuda-([0-9]+\.[0-9]+)-" + re.escape(arch_tag) + r"\.tar\.gz$")
    for asset in assets:
        name = asset.get("name", "")
        match = pattern.search(name)
        if match:
            candidates.append((_parse_ver_tuple(match.group(1)), match.group(1), asset))
    if not candidates:
        return None, None
    candidates.sort(key=lambda item: item[0])
    if cuda_version:
        target = _parse_ver_tuple(cuda_version)
        usable = [item for item in candidates if item[0] <= target]
        chosen = usable[-1] if usable else candidates[0]
    else:
        cu12 = [item for item in candidates if item[0][0] == 12]
        chosen = cu12[-1] if cu12 else candidates[0]
    return chosen[2], chosen[1]


def _fetch_release_metadata():
    repo = cfg_get("engine.repo", "ggml-org/llama.cpp")
    pin = str(cfg_get("engine.pin_version", "latest") or "latest")
    if pin == "latest":
        url = "https://api.github.com/repos/{}/releases/latest".format(repo)
    else:
        url = "https://api.github.com/repos/{}/releases/tags/{}".format(repo, pin)
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "colab-llm-benchmark"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _verify_asset_digest(file_path, asset):
    digest = str(asset.get("digest") or "")
    if not digest.startswith("sha256:"):
        return True
    expected = digest.split(":", 1)[1].strip().lower()
    hasher = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    actual = hasher.hexdigest().lower()
    if actual != expected:
        raise RuntimeError(
            "SHA-256 mismatch for {}: expected {}, got {}".format(
                asset.get("name"), expected, actual))
    return True


def install_prebuilt_llama_binary(cuda_version):
    """Download and verify a prebuilt Linux CUDA llama-server release."""
    release = _fetch_release_metadata()
    asset, cuda_label = select_cuda_release_asset(release, cuda_version)
    if asset is None:
        return None, "no matching Ubuntu CUDA release asset for {}".format(platform.machine())

    dest_dir = binary_install_dir()
    if dest_dir.exists():
        shutil.rmtree(dest_dir, ignore_errors=True)
    dest_dir.mkdir(parents=True, exist_ok=True)

    url = asset["browser_download_url"]
    LOG.info("Downloading prebuilt CUDA llama.cpp release %s (%s)",
             release.get("tag_name"), asset.get("name"))
    with tempfile.TemporaryDirectory(prefix="llama_dl_") as tmp:
        archive_path = Path(tmp) / asset["name"]
        req = urllib.request.Request(url, headers={"User-Agent": "colab-llm-benchmark"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(archive_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        _verify_asset_digest(archive_path, asset)
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(dest_dir)

    binary = find_llama_binary()
    if binary is None:
        return None, "extracted archive {} did not contain llama-server".format(asset["name"])
    verification = verify_llama_binary(binary)
    if not verification["ok"]:
        return None, verification["reason"]
    return verification, "installed prebuilt CUDA release {} (CUDA {})".format(
        release.get("tag_name"), cuda_label)


def build_llama_from_source():
    """Controlled, non-repeating CUDA source build fallback for llama-server."""
    dest_dir = binary_install_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    marker_path = dest_dir / ".build_state.json"
    cmake_args = str(cfg_get(
        "engine.source_build_cmake_args",
        "-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_BUILD_SERVER=ON",
    ))
    if marker_path.is_file():
        try:
            prev = json.loads(marker_path.read_text(encoding="utf-8"))
            if prev.get("cmake_args") == cmake_args and prev.get("status") == "failed":
                return None, "source build skipped (previous attempt with same flags failed)"
        except (ValueError, OSError):
            pass

    repo = cfg_get("engine.repo", "ggml-org/llama.cpp")
    timeout = int(cfg_get("engine.source_build_timeout_seconds", 1800))
    LOG.info("Starting controlled llama.cpp CUDA source build (one-time fallback)...")
    with tempfile.TemporaryDirectory(prefix="llama_src_") as tmp:
        src_dir = Path(tmp) / "llama.cpp"
        build_dir = src_dir / "build"
        clone = subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/{}.git".format(repo), str(src_dir)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300, check=False,
        )
        if clone.returncode != 0:
            marker_path.write_text(json.dumps({"cmake_args": cmake_args, "status": "failed"}))
            return None, "git clone failed: {}".format((clone.stdout or "")[-200:])

        cfg_cmd = ["cmake", "-B", str(build_dir), "-S", str(src_dir)] + cmake_args.split()
        cfg_done = subprocess.run(
            cfg_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=300, check=False,
        )
        if cfg_done.returncode != 0:
            marker_path.write_text(json.dumps({"cmake_args": cmake_args, "status": "failed"}))
            return None, "cmake configure failed: {}".format((cfg_done.stdout or "")[-300:])

        jobs = str(max(1, (os.cpu_count() or 2)))
        build_done = subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", jobs],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=timeout, check=False,
        )
        if build_done.returncode != 0:
            marker_path.write_text(json.dumps({"cmake_args": cmake_args, "status": "failed"}))
            return None, "cmake build failed: {}".format((build_done.stdout or "")[-300:])

        for artifact in build_dir.rglob("llama-server"):
            if artifact.is_file():
                shutil.copy2(artifact, dest_dir / "llama-server")
                break
        for lib in build_dir.rglob("*.so*"):
            if lib.is_file():
                shutil.copy2(lib, dest_dir / lib.name)

    binary = find_llama_binary()
    verification = verify_llama_binary(binary)
    if not verification["ok"]:
        marker_path.write_text(json.dumps({"cmake_args": cmake_args, "status": "failed"}))
        return None, verification["reason"]
    marker_path.write_text(json.dumps({"cmake_args": cmake_args, "status": "ok"}))
    return verification, "built llama-server from source with CUDA"


def runtime_compatibility():
    """Verify the host runtime supports standalone CUDA llama-server (Python 3.10-3.13+)."""
    version = sys.version_info
    python_ok = (version.major, version.minor) >= (3, 10)
    machine = platform.machine().lower()
    arch_ok = machine in ("x86_64", "amd64", "aarch64", "arm64")
    return {
        "python": "{}.{}".format(version.major, version.minor),
        "python_supported": python_ok,
        "machine": machine,
        "compatible": bool(python_ok and arch_ok),
    }


DEPENDENCY_REPORT = {"actions": [], "skipped": []}

# --------------------------------------------------------------------------- #
# 1. Light pure-python dependencies: install only what is missing
# --------------------------------------------------------------------------- #
_LIGHT_REQUIREMENTS = [
    ("huggingface_hub", "huggingface_hub>=0.25,<2"),
    ("ipywidgets", "ipywidgets>=8,<9"),
]

missing_light = [spec for module, spec in _LIGHT_REQUIREMENTS if import_or_none(module) is None]
if missing_light:
    ok, detail = pip_install(missing_light + ["--quiet"], timeout=900)
    if not ok:
        raise RuntimeError(
            "Could not install required notebook dependencies ({}). Details: {}"
            .format(", ".join(missing_light), detail))
    DEPENDENCY_REPORT["actions"].append("installed {}".format(", ".join(missing_light)))
else:
    DEPENDENCY_REPORT["skipped"].append("light deps already present")

# --------------------------------------------------------------------------- #
# 2. Standalone CUDA inference binary (llama-server)
# --------------------------------------------------------------------------- #
VERIFIED_ENGINE = None

if GPU is None:
    LOG.warning("No GPU: skipping CUDA llama-server installation.")
    DEPENDENCY_REPORT["actions"].append("skipped engine install (no GPU)")
else:
    existing_bin = find_llama_binary()
    if existing_bin is not None and cfg_get("engine.skip_install_if_cuda_capable", True):
        check_existing = verify_llama_binary(existing_bin)
        if check_existing["ok"]:
            VERIFIED_ENGINE = check_existing
            VERIFIED_ENGINE["install_source"] = "reused"
            LOG.info("llama-server already CUDA-capable (%s) - install skipped",
                     check_existing["version"])
            DEPENDENCY_REPORT["skipped"].append("llama-server {}".format(check_existing["version"]))
        else:
            LOG.warning("Existing llama-server failed verification (%s); reinstalling.",
                        check_existing["reason"])

    if VERIFIED_ENGINE is None:
        cuda_version = detect_cuda_version()
        prebuilt_exc = None
        try:
            verified, detail = install_prebuilt_llama_binary(cuda_version)
        except (OSError, urllib.error.URLError, RuntimeError, tarfile.TarError) as exc:
            verified, detail = None, str(exc)
            prebuilt_exc = exc

        if verified is not None:
            VERIFIED_ENGINE = verified
            VERIFIED_ENGINE["install_source"] = "prebuilt_cuda_release"
            DEPENDENCY_REPORT["actions"].append(detail)
        elif cfg_get("engine.allow_source_build_fallback", True):
            LOG.warning("Prebuilt CUDA binary unavailable (%s); trying controlled source build.",
                        detail)
            built, build_detail = build_llama_from_source()
            if built is not None:
                VERIFIED_ENGINE = built
                VERIFIED_ENGINE["install_source"] = "source_build"
                DEPENDENCY_REPORT["actions"].append(build_detail)
            else:
                raise RuntimeError(
                    "Could not provision a CUDA-enabled llama-server binary. "
                    "Prebuilt error: {}. Source build error: {}."
                    .format(detail or prebuilt_exc, build_detail))
        else:
            raise RuntimeError(
                "Could not install a prebuilt CUDA-enabled llama-server binary: {}"
                .format(detail or prebuilt_exc))

# --------------------------------------------------------------------------- #
# 3. Post-install verification & ENGINE metadata
# --------------------------------------------------------------------------- #
ENGINE = {}
if VERIFIED_ENGINE is not None:
    ENGINE = {
        "backend": "llama.cpp",
        "mode": "llama-server",
        "version": VERIFIED_ENGINE.get("version"),
        "binary_path": VERIFIED_ENGINE.get("binary_path"),
        "binary_dir": VERIFIED_ENGINE.get("binary_dir"),
        "install_source": VERIFIED_ENGINE.get("install_source"),
        "cuda_offload": bool(VERIFIED_ENGINE.get("cuda_capable")),
        "cuda_compiled": bool(VERIFIED_ENGINE.get("cuda_capable")),
        "cuda_devices": list(VERIFIED_ENGINE.get("devices") or []),
        "cuda_mentioned_in_system_info": bool(VERIFIED_ENGINE.get("cuda_mentioned_in_system_info")),
        "system_info_excerpt": VERIFIED_ENGINE.get("system_info_excerpt"),
        "architecture_ok": bool(VERIFIED_ENGINE.get("architecture_ok")),
        "driver_compatible": bool(VERIFIED_ENGINE.get("driver_compatible")),
        "runtime_compatibility": runtime_compatibility(),
        "note": ("llama-server CUDA device listing proves CUDA backend availability; "
                 "actual offload is verified by VRAM delta after a model is loaded"),
    }
    LOG.info("engine: %s | source=%s | CUDA devices=%s",
             ENGINE["version"], ENGINE["install_source"], len(ENGINE["cuda_devices"]))
    for device in ENGINE["cuda_devices"]:
        LOG.info("  backend device: %s", device)
else:
    LOG.warning("llama-server unavailable - download and scoring cells still work, "
                "generation does not.")

ENV["engine"] = ENGINE
ENV["dependency_actions"] = DEPENDENCY_REPORT["actions"]
LOG.info("dependency actions: %s", DEPENDENCY_REPORT["actions"] or ["none"])
