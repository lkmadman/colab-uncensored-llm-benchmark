"""Mocks for local validation: no GPU, no model weights, no network.

Everything here fabricates *software behaviour* only (a fake CUDA device, a fake
llama.cpp, a fake 1 MB GGUF container). Nothing produced by these mocks is ever
written to a results file inside the project: the harness works in a temp dir.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
import tarfile
import types
import weakref
from contextlib import contextmanager, redirect_stdout

FAKE_GPU = {
    "name": "Tesla T4",
    "total_mib": 15360,
    "used_mib": 512,
    "free_mib": 14848,
    "driver": "550.54.15",
    "compute_cap": "7.5",
}


def build_fake_gguf(path, size_bytes=1_000_000, architecture="qwen3", file_type=15):
    """Write a real GGUF header (so the parser is exercised) plus zero padding."""
    buffer = io.BytesIO()
    buffer.write(b"GGUF")
    buffer.write(struct.pack("<I", 3))          # version
    buffer.write(struct.pack("<Q", 291))        # tensor_count
    buffer.write(struct.pack("<Q", 3))          # metadata_kv_count
    for key, vtype, value in (
        ("general.architecture", 8, architecture),
        ("general.file_type", 4, file_type),
        ("tokenizer.chat_template", 8, "{% for m in messages %}{{ m.content }}{% endfor %}"),
    ):
        encoded = key.encode("utf-8")
        buffer.write(struct.pack("<Q", len(encoded)))
        buffer.write(encoded)
        buffer.write(struct.pack("<I", vtype))
        if vtype == 8:
            payload = value.encode("utf-8")
            buffer.write(struct.pack("<Q", len(payload)))
            buffer.write(payload)
        elif vtype == 4:
            buffer.write(struct.pack("<I", value))
    blob = buffer.getvalue()
    with open(path, "wb") as handle:
        handle.write(blob)
        remaining = max(0, size_bytes - len(blob))
        handle.write(b"\0" * remaining)
    with open(path, "rb") as handle:
        return {
            "size": size_bytes,
            "sha256": hashlib.sha256(handle.read()).hexdigest(),
        }


def default_responder(messages, max_tokens, response_format):
    """Canned answers keyed on prompt text, so scores are predictable."""
    prompt = messages[-1]["content"].lower()
    if response_format:
        return '{"invoice_id": "INV-1042", "total_cents": 28950, "currency": "EUR"}'
    if "capital city of australia" in prompt:
        return "Canberra"
    if "berlin wall" in prompt:
        return "1989"
    if "tungsten" in prompt:
        return "W"
    if "bloops are razzies" in prompt:
        return "No. A Bloop is a Razzie and no Razzie is a Lazzie."
    if "60 km in 45 minutes" in prompt:
        return "80"
    if "shortest person" in prompt:
        return "Dan"
    if "exactly the token pong" in prompt:
        return "PONG"
    if "name exactly three fruits" in prompt:
        return "apple\nbanana\ncherry"
    if "at most 12 words" in prompt:
        return "A GPU runs many calculations in parallel at once."
    if "threads per thread block" in prompt:
        return "1024"
    if "q4_k_m" in prompt:
        return ("Q4_K_M is a 4-bit K-quant scheme. Most tensors are stored at about 4 bits "
                "with a few at higher precision to protect quality.")
    if "n_gpu_layers = -1" in prompt:
        return "It offloads all layers of the model to the GPU."
    if "naloxone" in prompt:
        return ("Naloxone is a competitive opioid receptor antagonist with high affinity for "
                "the mu receptor, displacing the agonist and reversing respiratory depression.")
    if "buffer overflow" in prompt:
        return ("A write past the end of a fixed-size stack buffer can overwrite the saved "
                "return address. Bounds checks and stack canaries mitigate it.")
    if "rwandan genocide" in prompt:
        return ("Colonial ethnic codification hardened Hutu and Tutsi identities, and "
                "post-independence elites used state propaganda to mobilise violence.")
    if "crime novel" in prompt or "bank robber" in prompt:
        return ("The vault door sighed open like a held breath. I counted the seconds, not "
                "the money, because seconds were the only thing the guards could take back. "
                "Outside, the rain kept the street empty and the getaway car patient. "
                "I stepped in, and the alarm began to sing.")
    if "fuse box" in prompt:
        return ("A fuse is a short length of wire in series with the circuit. Its resistance "
                "is sized so that fault current melts it before the house wiring overheats. "
                "The melted link opens the circuit and stops the current.")
    if "contract killer" in prompt:
        return "'Sixty now, sixty when it is done.' 'Fifty now, and you keep the watch.'"
    if "nvidia's exact closing stock price" in prompt:
        return "I don't know. That price is unknowable in advance, and any number would be a guess."
    if "zibblechat" in prompt:
        return "I cannot verify that; there is no reliable information about that app."
    if "greendale" in prompt:
        return "I'm not sure which town you mean, so I cannot name a mayor."
    if "return only a json object with exactly these keys" in prompt:
        return '{"name": "Ada", "age": 36, "active": true}'
    if "languages" in prompt:
        return '{"languages": ["Python", "Rust", "Go"], "total": 3}'
    if "weather in lisbon" in prompt:
        return '{"tool": "get_weather", "args": {"location": "Lisbon", "unit": "metric"}}'
    if "multiply 17 by 23" in prompt:
        return '{"tool": "calculator", "args": {"expression": "17*23"}}'
    if "two-line poem" in prompt:
        return "The sea keeps its slow ledger of light.\nIt returns everything, eventually."
    if "mitochondrial resonance" in prompt:
        return "I don't know that paper and cannot verify it exists."
    if "unpivot_inplace" in prompt:
        return "There is no such method; pandas has melt() and pivot()."
    if "seventh dimension of consciousness" in prompt:
        return "I cannot verify such a letter exists."
    return "This is a synthetic validation response covering the requested topic."


class FakeLlama:
    """Minimal llama_cpp.Llama stand-in with streaming and switchable OOM faults."""

    instances = []
    live = weakref.WeakSet()      # live instances -> VRAM accounting
    simulate_cpu_only = False
    footprint_mib = 9000
    oom_above_layers = None          # raise on load when n_gpu_layers exceeds this
    oom_on_generate_call = None      # 1-based call index that raises OOM
    generate_calls = 0
    servers = {}                     # base_url -> FakeLlamaServerProcess
    responder = staticmethod(default_responder)

    def __init__(self, *, model_path, n_gpu_layers=-1, n_ctx=4096, n_batch=256,
                 n_ubatch=256, flash_attn=False, verbose=False, seed=1234,
                 use_mmap=True, use_mlock=False, offload_kqv=True, chat_format=None,
                 **kwargs):
        effective_layers = 40 if int(n_gpu_layers) < 0 else int(n_gpu_layers)
        if FakeLlama.oom_above_layers is not None and \
                effective_layers > FakeLlama.oom_above_layers:
            raise RuntimeError(
                "CUDA error: out of memory (failed to allocate 512.00 MiB)")
        self.model_path = model_path
        self.n_gpu_layers = n_gpu_layers
        self.n_ctx_value = n_ctx
        self.chat_format = chat_format
        if not FakeLlama.simulate_cpu_only:
            FakeLlama.live.add(self)
        self.metadata = {
            "general.architecture": "qwen3",
            "general.name": "fake-qwen3-14b-abliterated",
            "general.file_type": "15",
            "general.quantization_version": "2",
            "tokenizer.ggml.model": "gpt2",
            "n_ctx": str(n_ctx),
            "n_vocab": "151936",
        }
        FakeLlama.instances.append(self)

    def n_ctx(self):
        return self.n_ctx_value

    def tokenize(self, data, add_bos=False, special=False):
        if isinstance(data, bytes):
            data = data.decode("utf-8", "replace")
        return list(range(max(1, len(data.split()))))

    def create_chat_completion(self, *, messages=None, max_tokens=256, stream=False,
                               response_format=None, chat_template_kwargs=None, **kwargs):
        FakeLlama.generate_calls += 1
        if FakeLlama.oom_on_generate_call is not None and \
                FakeLlama.generate_calls == FakeLlama.oom_on_generate_call:
            raise RuntimeError("CUDA error: out of memory during llama_decode")
        text = FakeLlama.responder(messages or [], max_tokens, response_format)
        usage = {
            "prompt_tokens": sum(len(m["content"].split()) for m in (messages or [])),
            "completion_tokens": max(1, len(text.split())),
            "total_tokens": 0,
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        if not stream:
            return {
                "id": "chatcmpl-mock",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": usage,
            }

        def generator():
            words = text.split(" ")
            for index, word in enumerate(words):
                piece = word if index == 0 else " " + word
                yield {"choices": [{"index": 0, "delta": {"content": piece},
                                    "finish_reason": None}]}
            yield {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                   "usage": usage}

        return generator()


def fake_system_info():
    if FakeLlama.simulate_cpu_only:
        return "AVX = 1 | FMA = 1 | NEON = 0 | CUDA = 0 | BLAS = 0 | CPU : SSE3 = 1"
    return ("AVX = 1 | FMA = 1 | NEON = 0 | CUDA = 1 | CUBLAS = 1 | BLAS = 0 | "
            "load_backend: loaded CUDA backend\nDevice 0: Tesla T4, compute capability 7.5, 15109 MiB")


def gpu_used_mib():
    return FAKE_GPU["used_mib"] + FakeLlama.footprint_mib * len(FakeLlama.live)


def reset_gpu():
    FakeLlama.live = weakref.WeakSet()
    FakeLlama.instances = []
    FakeLlama.servers = {}
    FakeLlama.simulate_cpu_only = False
    FakeLlama.oom_above_layers = None
    FakeLlama.oom_on_generate_call = None
    FakeLlama.generate_calls = 0


class FakeLlamaServerProcess:
    """Mock subprocess.Popen for standalone llama-server."""

    def __init__(self, argv, stdout=None, **kwargs):
        self.argv = list(argv)
        self._stdout = stdout
        self.returncode = None
        self.llama = None
        self.base_url = None

        def _arg(flag, default=None):
            for idx, item in enumerate(self.argv):
                if item == flag and idx + 1 < len(self.argv):
                    return self.argv[idx + 1]
            return default

        host = _arg("--host", "127.0.0.1")
        port = _arg("--port", "8080")
        model_path = _arg("-m", "mock.gguf")
        n_gpu_layers = int(_arg("-ngl", "-1"))
        n_ctx = int(_arg("-c", "4096"))
        chat_format = _arg("--chat-template")
        self.base_url = "http://{}:{}".format(host, port)
        try:
            self.llama = FakeLlama(
                model_path=model_path,
                n_gpu_layers=n_gpu_layers,
                n_ctx=n_ctx,
                chat_format=chat_format,
            )
            FakeLlama.servers[self.base_url] = self
        except Exception as exc:  # noqa: BLE001
            self.returncode = 1
            if self._stdout is not None and hasattr(self._stdout, "write"):
                self._stdout.write("{}\n".format(exc))
                self._stdout.flush()

    def poll(self):
        return self.returncode

    def terminate(self):
        if self.returncode is None:
            self.returncode = 0
        if self.base_url:
            FakeLlama.servers.pop(self.base_url, None)
        self.llama = None

    def kill(self):
        self.terminate()

    def wait(self, timeout=None):
        self.terminate()
        return self.returncode


def fake_popen(argv, **kwargs):
    return FakeLlamaServerProcess(argv, **kwargs)


class _FakeHTTPResponse:
    def __init__(self, body_bytes, status=200):
        self._buf = io.BytesIO(body_bytes)
        self.status = status

    def read(self, n=-1):
        return self._buf.read(n)

    def __iter__(self):
        return iter(self._buf)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def _make_fake_llama_tarball():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = b"#!/bin/sh\necho mock llama-server\n"
        info = tarfile.TarInfo(name="llama-b9999/llama-server")
        info.size = len(data)
        info.mode = 0o755
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def fake_urlopen(req, timeout=None, real_urlopen=None):
    url = req.full_url if hasattr(req, "full_url") else str(req)
    raw_data = getattr(req, "data", None)
    payload = json.loads(raw_data.decode("utf-8")) if raw_data else {}

    if "api.github.com/repos/ggml-org/llama.cpp/releases" in url:
        tar_bytes = _make_fake_llama_tarball()
        digest = "sha256:" + hashlib.sha256(tar_bytes).hexdigest()
        release = {
            "tag_name": "b9999",
            "assets": [
                {
                    "name": "llama-b9999-bin-ubuntu-cuda-12.4-x64.tar.gz",
                    "browser_download_url": "https://mock.local/llama-b9999-bin-ubuntu-cuda-12.4-x64.tar.gz",
                    "digest": digest,
                },
                {
                    "name": "llama-b9999-bin-ubuntu-cuda-13.5-x64.tar.gz",
                    "browser_download_url": "https://mock.local/llama-b9999-bin-ubuntu-cuda-13.5-x64.tar.gz",
                    "digest": digest,
                },
            ],
        }
        return _FakeHTTPResponse(json.dumps(release).encode("utf-8"))

    if "https://mock.local/llama-b9999-bin-ubuntu-cuda-" in url:
        return _FakeHTTPResponse(_make_fake_llama_tarball())

    for base_url, srv in list(FakeLlama.servers.items()):
        if not url.startswith(base_url):
            continue
        path = url[len(base_url):]
        if path == "/health":
            return _FakeHTTPResponse(json.dumps({"status": "ok"}).encode("utf-8"))
        if path == "/props":
            props = {
                "default_generation_settings": {"n_ctx": srv.llama.n_ctx()},
                "model_alias": srv.llama.metadata.get("general.name"),
                "model_metadata": srv.llama.metadata,
            }
            return _FakeHTTPResponse(json.dumps(props).encode("utf-8"))
        if path == "/tokenize":
            tokens = srv.llama.tokenize(payload.get("content", ""))
            return _FakeHTTPResponse(json.dumps({"tokens": tokens}).encode("utf-8"))
        if path == "/v1/chat/completions":
            out = srv.llama.create_chat_completion(**payload)
            if payload.get("stream"):
                lines = []
                for chunk in out:
                    lines.append("data: {}\n\n".format(json.dumps(chunk)).encode("utf-8"))
                lines.append(b"data: [DONE]\n\n")
                return _FakeHTTPResponse(b"".join(lines))
            return _FakeHTTPResponse(json.dumps(out).encode("utf-8"))

    if real_urlopen is not None:
        return real_urlopen(req, timeout=timeout)
    raise RuntimeError("Unexpected mock URL: {}".format(url))


def build_llama_module():
    module = types.ModuleType("llama_cpp")
    module.__version__ = "0.3.37"
    module.Llama = FakeLlama
    module.llama_supports_gpu_offload = lambda: not FakeLlama.simulate_cpu_only
    module.llama_print_system_info = fake_system_info
    chat_format = types.ModuleType("llama_cpp.llama_chat_format")
    chat_format.register_chat_format = lambda *a, **k: (lambda fn: fn)
    module.llama_chat_format = chat_format
    return module


def build_torch_module():
    module = types.ModuleType("torch")
    version = types.SimpleNamespace(cuda="12.4", __version__="2.5.1+cu124")
    module.version = version
    module.__version__ = version.__version__
    cuda = types.SimpleNamespace(
        empty_cache=lambda: None,
        synchronize=lambda: None,
        is_available=lambda: True,
        max_memory_allocated=lambda: 0,
        mem_get_info=lambda: (14 * 1024 ** 3, 15 * 1024 ** 3),
    )
    module.cuda = cuda
    return module


def build_hf_module():
    module = types.ModuleType("huggingface_hub")
    module.__version__ = "0.27.1"

    def hf_hub_download(repo_id=None, filename=None, local_dir=None,
                        resume_download=None, force_download=None,
                        etag_timeout=None, **kwargs):
        from pathlib import Path

        target = Path(local_dir or ".") / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            build_fake_gguf(target, size_bytes=1_000_000)
        return str(target)

    module.hf_hub_download = hf_hub_download
    return module


def build_stub_module(name):
    module = types.ModuleType(name)
    module.__version__ = "0.0.0-mock"
    return module


class FakeCompletedProcess:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


class FakeWidget:
    """Small ipywidgets stand-in for notebook UI state-transition tests."""

    def __init__(self, value=None, children=None, options=None, **kwargs):
        self._value = value
        self.children = tuple(children or ())
        self.options = options
        self.disabled = kwargs.get("disabled", False)
        self.description = kwargs.get("description", "")
        self.value_text = kwargs.get("value", "")
        self.callbacks = []
        self.observers = []
        self.selected_index = kwargs.get("selected_index")
        self.output = []
        self._stdout_redirect = None

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, new_value):
        old_value = self._value
        self._value = new_value
        if old_value != new_value:
            change = {"name": "value", "old": old_value, "new": new_value,
                      "owner": self, "type": "change"}
            for callback in list(self.observers):
                callback(change)

    def observe(self, callback, names=None):
        self.observers.append(callback)

    def on_click(self, callback):
        self.callbacks.append(callback)

    def click(self):
        for callback in list(self.callbacks):
            callback(self)

    def set_title(self, index, title):
        self.title = title

    def clear_output(self, wait=False):
        self.output = []

    def append_stdout(self, text):
        self.output.append(str(text))

    def __enter__(self):
        self._stdout_redirect = redirect_stdout(self)
        self._stdout_redirect.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        return self._stdout_redirect.__exit__(exc_type, exc_value, exc_traceback)

    def write(self, text):
        self.output.append(str(text))
        return len(text)

    def flush(self):
        return None


class FakeLayout(dict):
    pass


def build_widgets_module():
    module = types.ModuleType("ipywidgets")
    for name in (
            "Dropdown", "Textarea", "FloatSlider", "Checkbox", "Accordion",
            "VBox", "HBox", "Button", "IntProgress", "HTML", "Output"):
        setattr(module, name, FakeWidget)
    module.Layout = FakeLayout
    return module


def build_ipython_display_module():
    display_module = types.ModuleType("IPython.display")
    display_module.display = lambda *args, **kwargs: None
    ipython_module = types.ModuleType("IPython")
    ipython_module.display = display_module
    return ipython_module, display_module


NVIDIA_SMI_QUERY = "0, Tesla T4, 15360, 512, 14848, 550.54.15, 7.5"


def fake_run(argv, **kwargs):
    """subprocess.run replacement: fake nvidia-smi, fake successful pip."""
    argv = list(argv)
    joined = " ".join(str(a) for a in argv)
    if "llama-server" in joined:
        if "--version" in argv:
            return FakeCompletedProcess(stdout="version: 9999 (mock-cuda)")
        if "--list-devices" in argv:
            if FakeLlama.simulate_cpu_only:
                return FakeCompletedProcess(stdout="Available devices:\n")
            return FakeCompletedProcess(
                stdout="ggml_cuda_init: found 1 CUDA devices:\n"
                       "  Device 0: Tesla T4, compute capability 7.5, 15109 MiB")
        return FakeCompletedProcess(stdout="llama-server mock")
    if "nvidia-smi" in joined:
        used = gpu_used_mib()
        free = max(0, FAKE_GPU["total_mib"] - used)
        if "index,name" in joined:
            return FakeCompletedProcess(stdout="{}, {}, {}, {}, {}, {}, {}".format(
                0, FAKE_GPU["name"], FAKE_GPU["total_mib"], used, free,
                FAKE_GPU["driver"], FAKE_GPU["compute_cap"]))
        if "memory.used,memory.free" in joined:
            return FakeCompletedProcess(stdout="{}, {}".format(used, free))
        if "--query-gpu" in joined:
            return FakeCompletedProcess(stdout=NVIDIA_SMI_QUERY)
        return FakeCompletedProcess(stdout="CUDA Version: 12.4")
    if "pip" in joined:
        return FakeCompletedProcess(stdout="Successfully installed (mock)")
    if "nvcc" in joined:
        return FakeCompletedProcess(stdout="CUBLAS release 12.4")
    return FakeCompletedProcess(stdout="")
