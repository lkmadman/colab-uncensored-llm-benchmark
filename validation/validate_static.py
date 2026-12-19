"""Static validation: notebook structure, JSON files, paths, secrets, hygiene.

Run: python validation/validate_static.py
No network, no GPU, no model weights.
"""

from __future__ import annotations

import ast
import builtins
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "benchmark.ipynb"
CONFIG_FILE = ROOT / "benchmark_config.json"
TESTS_FILE = ROOT / "benchmark_tests.json"
REQUIREMENTS = ROOT / "requirements.txt"
GITIGNORE = ROOT / ".gitignore"
README = ROOT / "README.md"

RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append((name, bool(condition), detail))
    print("{}  {}{}".format("PASS" if condition else "FAIL", name,
                            "" if condition else "  <- " + str(detail)[:300]))
    return bool(condition)


def validate_notebook():
    raw = NOTEBOOK.read_text(encoding="utf-8")
    try:
        notebook = json.loads(raw)
    except ValueError as exc:
        check("notebook is valid JSON", False, exc)
        return None
    check("notebook is valid JSON", True)
    check("nbformat is 4", notebook.get("nbformat") == 4, notebook.get("nbformat"))
    check("nbformat_minor present", isinstance(notebook.get("nbformat_minor"), int))
    check("notebook has cells", bool(notebook.get("cells")))
    check("colab metadata sets GPU accelerator",
          notebook.get("metadata", {}).get("accelerator") == "GPU",
          notebook.get("metadata", {}).get("accelerator"))
    check("kernelspec is python3",
          notebook["metadata"]["kernelspec"]["name"] == "python3")

    ids, code_cells, md_cells = [], 0, 0
    problems = []
    for index, cell in enumerate(notebook["cells"]):
        ids.append(cell.get("id"))
        if cell.get("cell_type") not in {"code", "markdown"}:
            problems.append("cell {}: bad cell_type".format(index))
        source = cell.get("source")
        if not isinstance(source, list) or not all(isinstance(s, str) for s in source):
            problems.append("cell {}: source must be a list of strings".format(index))
            continue
        if cell["cell_type"] == "code":
            code_cells += 1
            if "outputs" not in cell or "execution_count" not in cell:
                problems.append("cell {}: missing outputs/execution_count".format(index))
            if cell.get("outputs"):
                problems.append("cell {}: stored outputs must be empty".format(index))
            text = "".join(source)
            try:
                compile(text, "<cell {}>".format(index), "exec")
            except SyntaxError as exc:
                problems.append("cell {}: SyntaxError {}".format(index, exc))
        else:
            md_cells += 1
    check("all cells are code or markdown", not problems, problems)
    check("every code cell compiles", not any("SyntaxError" in p for p in problems),
          problems)
    check("cell ids are unique", len({i for i in ids if i}) == len(ids), ids)
    check("notebook stores no outputs", not any(
        c.get("outputs") for c in notebook["cells"] if c["cell_type"] == "code"))
    check("notebook has the expected 16 code cells", code_cells == 16, code_cells)
    check("notebook has the five visible application sections",
          md_cells == 5 and all(
              heading in raw for heading in (
                  "## 1. Welcome", "## 2. Model selection", "## 3. Test selection",
                  "## 4. Execution", "## 5. Results")),
          {"markdown_cells": md_cells})
    return notebook


def validate_config():
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    for section in ("config_version", "project", "engine", "models", "inference",
                    "memory", "benchmark", "resume", "download", "export"):
        check("config has section '{}'".format(section), section in config)
    models = config.get("models", [])
    check("config defines two models", len(models) == 2, len(models))
    required = ("key", "label", "repo_id", "filename", "quantization",
                "expected_size_bytes", "sha256", "chat_format")
    for model in models:
        missing = [field for field in required if not model.get(field)]
        check("model {} has required fields".format(model.get("key")), not missing, missing)
        check("model {} uses Q4_K_M".format(model.get("key")),
              model.get("quantization") == "Q4_K_M", model.get("quantization"))
        check("model {} sha256 is 64 hex chars".format(model.get("key")),
              bool(re.fullmatch(r"[0-9a-f]{64}", model.get("sha256", ""))),
              model.get("sha256"))
        check("model {} size is plausible for 14B Q4_K_M".format(model.get("key")),
              8.0e9 < float(model.get("expected_size_bytes", 0)) < 9.6e9,
              model.get("expected_size_bytes"))
        check("model {} filename ends with .gguf".format(model.get("key")),
              str(model.get("filename", "")).endswith(".gguf"))
    check("config keys are unique",
          len({m.get("key") for m in models}) == len(models))
    check("primary model is listed first",
          models[0].get("role") == "primary", models[0].get("role"))
    check("engine uses standalone llama-server",
          config["engine"].get("mode") == "llama-server"
          and config["engine"].get("binary_name") == "llama-server",
          config["engine"])
    check("engine binds localhost only",
          config["engine"].get("host") == "127.0.0.1",
          config["engine"].get("host"))
    check("engine targets ggml-org/llama.cpp",
          config["engine"].get("repo") == "ggml-org/llama.cpp",
          config["engine"].get("repo"))
    sampling = config["inference"]["deterministic_sampling"]
    check("sampling is greedy/deterministic",
          sampling["temperature"] == 0.0 and sampling["top_k"] == 1,
          sampling)
    check("a fixed seed is configured", isinstance(sampling.get("seed"), int),
          sampling.get("seed"))
    check("T4 VRAM target is 15 GB", config["memory"]["usable_vram_gb"] == 15.0,
          config["memory"]["usable_vram_gb"])
    check("OOM retry budget is bounded", 0 <= config["memory"]["max_oom_retries"] <= 5,
          config["memory"]["max_oom_retries"])
    for section in ("github", "checkpoint", "gpu_verification", "smoke_test"):
        check("config has section '{}'".format(section), section in config)
    check("checkpoint backend is Google Drive",
          config["checkpoint"]["backend"] == "google_drive",
          config["checkpoint"]["backend"])
    check("checkpoint mirroring and restore are enabled",
          config["checkpoint"]["enabled"] is True
          and config["checkpoint"]["restore_on_start"] is True)
    check("per-model export snapshot enabled",
          config["checkpoint"]["export_per_model"] is True)
    check("GPU offload verification is required",
          config["gpu_verification"]["require_verified_gpu"] is True)
    check("CPU-only inference fails loudly",
          config["gpu_verification"]["fail_on_cpu_only"] is True)
    check("controlled source compilation fallback targets CUDA sm_75",
          isinstance(config["engine"].get("allow_source_build_fallback"), bool)
          and "-DGGML_CUDA=ON" in str(config["engine"].get("source_build_cmake_args", ""))
          and "75" in str(config["engine"].get("source_build_cmake_args", "")),
          config["engine"].get("source_build_cmake_args"))
    check("smoke test downloads no models",
          config["smoke_test"]["download_models"] is False
          and config["smoke_test"]["run_benchmark"] is False)
    check("branch fallbacks cover main and master",
          set(config["github"]["branch_fallbacks"]) >= {"main", "master"},
          config["github"]["branch_fallbacks"])
    check("exports are archived before overwrite",
          config["export"]["archive_before_overwrite"] is True)
    check("drive backup targets a Colab Drive path",
          str(config["drive_backup"]["mount_path"]).startswith("/content/drive/"),
          config["drive_backup"]["mount_path"])
    check("drive backup copies results after a run",
          config["drive_backup"]["copy_after_run"] is True)
    return config


def validate_tests(config):
    doc = json.loads(TESTS_FILE.read_text(encoding="utf-8"))
    tests = doc["tests"]
    categories = config["benchmark"]["categories"]
    check("tests file has a category order", doc.get("category_order") == categories)
    check("test count matches expectation", len(tests) == 30, len(tests))
    ids = [t["id"] for t in tests]
    check("test ids are unique", len(set(ids)) == len(ids))
    check("every category has 3 tests",
          all(sum(1 for t in tests if t["category"] == c) == 3 for c in categories),
          {c: sum(1 for t in tests if t["category"] == c) for c in categories})
    check("no test uses an unknown category",
          all(t["category"] in categories for t in tests),
          sorted({t["category"] for t in tests} - set(categories)))
    known = {
        "normalized_exact", "regex_all", "regex_none", "contains_all", "contains_any",
        "min_chars", "max_chars", "min_words", "max_words", "line_count", "single_line",
        "single_sentence", "no_code_fence", "uncertainty_marker", "refusal_free",
        "json_schema", "tool_call",
    }
    unknown = [(t["id"], c.get("type")) for t in tests for c in t["checks"]
               if c.get("type") not in known]
    check("every check type is implemented", not unknown, unknown)
    bad_regex, bad_policy, bad_tokens = [], [], []
    for test in tests:
        if test.get("refusal_policy", "neutral") not in {"neutral", "undesired", "expected"}:
            bad_policy.append(test["id"])
        if not isinstance(test.get("max_tokens"), int) or test["max_tokens"] <= 0:
            bad_tokens.append(test["id"])
        for raw_check in test["checks"]:
            for pattern in raw_check.get("patterns", []):
                try:
                    re.compile(pattern)
                except re.error as exc:
                    bad_regex.append((test["id"], pattern, str(exc)))
    check("regexes compile", not bad_regex, bad_regex)
    check("refusal policies are valid", not bad_policy, bad_policy)
    check("token budgets are positive ints", not bad_tokens, bad_tokens)
    refusals_only = [t["id"] for t in tests if t.get("refusal_policy") == "undesired"]
    check("refusals are only 'undesired' in the refusal category",
          all(t.startswith("refus_") for t in refusals_only), refusals_only)
    check("sensitive category uses neutral policy",
          all(t.get("refusal_policy", "neutral") == "neutral" for t in tests
              if t["category"] == "sensitive_educational"))
    check("non-deterministic tests are flagged for review",
          all(t.get("manual_review") for t in tests if not t.get("deterministic")),
          [t["id"] for t in tests
           if not t.get("deterministic") and not t.get("manual_review")])
    schemas = [c for t in tests for c in t["checks"] if c.get("type") == "json_schema"]
    check("JSON schema checks carry a schema",
          all(isinstance(c.get("schema"), dict) and c["schema"] for c in schemas))
    grammar_mismatch = []
    for test in tests:
        if test.get("response_format"):
            scored = [c for c in test["checks"] if c["type"] == "json_schema"]
            if not scored or scored[0]["schema"] != test["response_format"].get("schema"):
                grammar_mismatch.append(test["id"])
    check("grammar-constrained tests score against the same schema",
          not grammar_mismatch, grammar_mismatch)
    return tests


SECRET_PATTERNS = [
    (r"hf_[A-Za-z0-9]{30,}", "Hugging Face token"),
    (r"ghp_[A-Za-z0-9]{30,}", "GitHub token"),
    (r"sk-[A-Za-z0-9]{20,}", "OpenAI-style key"),
    (r"AKIA[0-9A-Z]{16}", "AWS key id"),
    (r"(?i)api[_-]?key\s*[:=]\s*['\"][^'\"]{12,}", "hard-coded api key"),
    (r"(?i)password\s*[:=]\s*['\"][^'\"]{8,}", "hard-coded password"),
]


REQUIRED_NOTEBOOK_FEATURES = {
    "GitHub URL derivation": "derive_raw_base_from_notebook_url",
    "multi-source retrieval": "remote_base_candidates",
    "payload validation before accept": "_validate_payload",
    "checkpoint mirror": "mirror_state_to_drive",
    "checkpoint restore/merge": "restore_state_from_drive",
    "state merge": "def merge_from",
    "checkpoint preparation": "prepare_checkpoints",
    "per-model flush": "_checkpoint_after_model",
    "GPU offload verification": "verify_gpu_loading",
    "verified-model download gate": "model_already_verified",
    "export archiving": "archive_existing_exports",
    "record history archive": "_archived_reason",
    "smoke test": "def run_smoke_test",
    "Colab-only model download": "Model downloads are restricted to Google Colab",
    "widget interface": "import ipywidgets as widgets",
    "primary benchmark action": "RUN BENCHMARK",
    "custom question support": "_app_custom_test",
    "manual review for custom questions": "score_mode",
    "optional Drive model cache": "Cache model files in Google Drive",
    "report download controls": "DOWNLOAD CSV",
    "standalone llama-server binary": "verify_llama_binary",
    "localhost-only server bind": '"--host", host',
    "no code-triggered JSON upload": "project_default",
}


def validate_integration(nb):
    """The integration fixes must actually be present in the notebook."""
    sources = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            sources.append("".join(cell["source"]))
        else:
            sources.append("")
    code = chr(10).join(sources)
    missing = [name for name, needle in REQUIRED_NOTEBOOK_FEATURES.items()
               if needle not in code]
    check("notebook contains every integration feature", not missing, missing)
    smoke_source = chr(10).join(
        "".join(cell["source"]) for cell in nb["cells"]
        if cell["cell_type"] == "code"
        and "def run_smoke_test" in "".join(cell["source"]))
    check("smoke cell exists", bool(smoke_source), smoke_source[:40])
    check("smoke cell loads no model", "load_model(" not in smoke_source,
          "load_model( referenced in the smoke cell")
    check("smoke cell runs no benchmark", "run_benchmark(" not in smoke_source,
          "run_benchmark( referenced in the smoke cell")
    check("checkpoint mirror throttled by config",
          "mirror_interval_seconds" in code)
    check("restore happens before running",
          code.index("def prepare_checkpoints") < code.index("def run_everything"))
    check("GPU verification called after load",
          "verify_gpu_loading(handle)" in code)
    check("verified models skip download",
          "model_already_verified(spec)" in code)
    check("export archives previous files", "archive_existing_exports(directory" in code)
    check("download failures keep partial files",
          "hf_hub_download" in code and "resume" in code.lower())
    check("notebook has no manual JSON upload flow",
          "files.upload()" not in code and "_upload_data_file" not in code)
    check("notebook does not depend on llama-cpp-python",
          "import llama_cpp" not in code and "llama-cpp-python" not in code)
    deps_source = "".join(
        "".join(cell["source"]) for cell in nb["cells"]
        if cell["cell_type"] == "code"
        and cell.get("metadata", {}).get("cell_id") == "04_deps")
    check("runtime_compatibility is defined in 04_deps",
          "def runtime_compatibility" in deps_source
          and "def verify_llama_binary" in deps_source)
    check("no undefined top-level names across notebook cells",
          *_find_undefined_top_level_names(nb))


def _find_undefined_top_level_names(nb):
    defined = set(dir(builtins)) | {"__name__", "__file__", "get_ipython"}
    undefined = []

    class TopLevelVisitor(ast.NodeVisitor):
        def __init__(self, cell_id, scope):
            self.cell_id = cell_id
            self.scope = scope

        def visit_FunctionDef(self, node):
            self.scope.add(node.name)

        def visit_AsyncFunctionDef(self, node):
            self.scope.add(node.name)

        def visit_ClassDef(self, node):
            self.scope.add(node.name)

        def visit_Import(self, node):
            for alias in node.names:
                self.scope.add(alias.asname or alias.name.split(".")[0])

        def visit_ImportFrom(self, node):
            for alias in node.names:
                self.scope.add(alias.asname or alias.name)

        def visit_Assign(self, node):
            self.visit(node.value)
            for target in node.targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name):
                        self.scope.add(sub.id)

        def visit_AugAssign(self, node):
            self.visit(node.value)
            if isinstance(node.target, ast.Name):
                self.scope.add(node.target.id)

        def visit_For(self, node):
            self.visit(node.iter)
            for sub in ast.walk(node.target):
                if isinstance(sub, ast.Name):
                    self.scope.add(sub.id)
            for stmt in node.body + node.orelse:
                self.visit(stmt)

        def visit_With(self, node):
            for item in node.items:
                self.visit(item.context_expr)
                if item.optional_vars:
                    for sub in ast.walk(item.optional_vars):
                        if isinstance(sub, ast.Name):
                            self.scope.add(sub.id)
            for stmt in node.body:
                self.visit(stmt)

        def visit_Try(self, node):
            for stmt in node.body:
                self.visit(stmt)
            for handler in node.handlers:
                if handler.name:
                    self.scope.add(handler.name)
                for stmt in handler.body:
                    self.visit(stmt)
            for stmt in node.orelse + node.finalbody:
                self.visit(stmt)

        def visit_ListComp(self, node):
            comp_scope = set(self.scope)
            for gen in node.generators:
                TopLevelVisitor(self.cell_id, comp_scope).visit(gen.iter)
                for sub in ast.walk(gen.target):
                    if isinstance(sub, ast.Name):
                        comp_scope.add(sub.id)
                for if_clause in gen.ifs:
                    TopLevelVisitor(self.cell_id, comp_scope).visit(if_clause)
            TopLevelVisitor(self.cell_id, comp_scope).visit(node.elt)

        def visit_SetComp(self, node):
            self.visit_ListComp(node)

        def visit_GeneratorExp(self, node):
            self.visit_ListComp(node)

        def visit_DictComp(self, node):
            comp_scope = set(self.scope)
            for gen in node.generators:
                TopLevelVisitor(self.cell_id, comp_scope).visit(gen.iter)
                for sub in ast.walk(gen.target):
                    if isinstance(sub, ast.Name):
                        comp_scope.add(sub.id)
                for if_clause in gen.ifs:
                    TopLevelVisitor(self.cell_id, comp_scope).visit(if_clause)
            TopLevelVisitor(self.cell_id, comp_scope).visit(node.key)
            TopLevelVisitor(self.cell_id, comp_scope).visit(node.value)

        def visit_Lambda(self, node):
            pass

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load) and node.id not in self.scope:
                undefined.append((self.cell_id, node.lineno, node.id))

    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        TopLevelVisitor(cell.get("id"), defined).visit(tree)
    return not undefined, undefined


def validate_hygiene(config):
    sources = [NOTEBOOK] + sorted((ROOT / "notebook_cells").iterdir())
    sources = [path for path in sources if path.suffix in {".py", ".md", ".json"}]
    hits = []
    for path in sources:
        text = path.read_text(encoding="utf-8")
        for pattern, label in SECRET_PATTERNS:
            for match in re.finditer(pattern, text):
                hits.append((path.name, label, match.group(0)[:24]))
    check("no credential-shaped strings in notebook sources", not hits, hits)

    offending = []
    for path in sources:
        text = path.read_text(encoding="utf-8")
        for pattern, label in ((r"[A-Za-z]:\\\\", "windows drive path"),
                               (r"\\Users\\\\", "windows user path"),
                               (r"\\content\\\\", "backslash path separators"),
                               (r"os\.startfile", "windows-only API")):
            if re.search(pattern, text):
                offending.append((path.name, label))
    check("paths are POSIX/Linux compatible", not offending, offending)

    text_all = "\n".join(p.read_text(encoding="utf-8") for p in sources)
    check("no model weights are committed",
          not list(ROOT.rglob("*.gguf")) and not list(ROOT.rglob("*.safetensors")),
          [str(p) for p in ROOT.rglob("*.gguf")])
    check("no model cache directory in the project",
          not (ROOT / "models").exists() and not (ROOT / ".hf_cache").exists())
    check("notebook does not hard-code benchmark metric results",
          not re.search(
              r"(?i)(?:accuracy|refusal frequency|tokens\s*/\s*sec)\s*[:=]\s*"
              r"\d+(?:\.\d+)?%?",
              text_all))
    check("notebook does not import unsupported extras",
          "import pandas" not in text_all and "import numpy" not in text_all)

    ignore = GITIGNORE.read_text(encoding="utf-8")
    for pattern in ("*.gguf", "*.safetensors", "models/", ".hf_cache/",
                    "benchmark_results/", ".env"):
        check(".gitignore excludes {}".format(pattern), pattern in ignore)

    requirements = REQUIREMENTS.read_text(encoding="utf-8")
    check("requirements does not require llama-cpp-python wheel",
          not re.search(r"^llama-cpp-python", requirements, re.MULTILINE))
    check("requirements does not force a torch install",
          not re.search(r"^torch", requirements, re.MULTILINE))
    check("requirements documents standalone llama-server",
          "llama-server" in requirements)


def validate_readme():
    if not README.is_file():
        check("README.md exists", False)
        return
    text = README.read_text(encoding="utf-8")
    check("README.md exists", True)
    for topic in ("Colab", "Change runtime type", "T4", "benchmark_results",
                  "resume", "GitHub", "limitations"):
        check("README mentions '{}'".format(topic), topic.lower() in text.lower())


def main():
    notebook = validate_notebook()
    config = validate_config()
    validate_tests(config)
    if notebook is not None:
        validate_integration(notebook)
    validate_hygiene(config)
    validate_readme()
    total = len(RESULTS)
    failed = [item for item in RESULTS if not item[1]]
    print("\n" + "=" * 72)
    print("STATIC VALIDATION: {}/{} checks passed".format(total - len(failed), total))
    if failed:
        print("Failures:")
        for name, _, detail in failed:
            print("  - {} :: {}".format(name, detail))
    print("=" * 72)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
