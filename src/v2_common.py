"""Versioned v2 I/O, provenance, and concept-level uncertainty utilities."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS_V2 = ROOT / "results_v2"
CONFIG_PATH = RESULTS_V2 / "config.json"
V2_CENTER_SCOPE = "split_A"
N_BOOT = 10_000
BOOT_SEED = 42
PAPER_FIGURE_MAP = {
    1: "fig1_schematic",
    2: "fig3_static",
    3: "fig2_dynamics",
    4: "fig7_robustness",
    5: "fig4_crosslayer",
    6: "fig6_compositionality",
    7: "fig5_bridge",
}
_HASH_CACHE: dict[Path, tuple[int, int, str]] = {}


def sha256_file(path: str | Path) -> str:
    path = Path(path).resolve()
    stat = path.stat()
    cached = _HASH_CACHE.get(path)
    if cached and cached[:2] == (stat.st_mtime_ns, stat.st_size):
        return cached[2]
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    digest = h.hexdigest()
    _HASH_CACHE[path] = (stat.st_mtime_ns, stat.st_size, digest)
    return digest


def sha256_array(array: np.ndarray) -> str:
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(json.dumps(list(a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def paper_main_changed_from_v1() -> bool:
    baseline_path = RESULTS_V2 / "input_hashes.json"
    if not baseline_path.exists():
        return False
    baseline = json.loads(baseline_path.read_text())["sha256"]
    main = ROOT / "paper" / "main.md"
    return main.exists() and sha256_file(main) != baseline["paper/main.md"]


def paper_figures_synchronized() -> bool:
    for stem in PAPER_FIGURE_MAP.values():
        for suffix in (".png", ".pdf"):
            source = RESULTS_V2 / "figures" / f"{stem}{suffix}"
            target = ROOT / "paper" / "figures" / f"{stem}{suffix}"
            if not source.exists() or not target.exists():
                return False
            if sha256_file(source) != sha256_file(target):
                return False
    return True


def code_version() -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    source_files = (sorted((ROOT / "src").glob("*.py"))
                    + sorted((ROOT / "scripts").glob("*.py"))
                    + sorted((ROOT / "scripts").glob("*.sh")))
    return {
        "base_commit": git("rev-parse", "HEAD"),
        "source_dirty": bool(git("status", "--short", "--", "src", "scripts")),
        "source_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in source_files},
    }


def make_metadata(input_paths=(), vocab_paths=(), extra: dict | None = None) -> dict:
    inputs = [Path(p).resolve() for p in input_paths]
    vocabs = [Path(p).resolve() for p in vocab_paths]
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "version": "v2",
            "center_scope": V2_CENTER_SCOPE,
            "config_path": str(CONFIG_PATH.relative_to(ROOT)),
            "config_sha256": sha256_file(CONFIG_PATH),
        },
        "code": code_version(),
        "input_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in inputs},
        "vocab_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in vocabs},
    }
    if extra:
        metadata.update(extra)
    return metadata


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value)}")


def save_json(path: str | Path, payload: dict, input_paths=(), vocab_paths=(), extra_metadata=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    provenance = make_metadata(input_paths, vocab_paths, extra_metadata)
    payload["metadata"] = {**payload.get("metadata", {}), **provenance}
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=_json_default))


def row_cosines(pred: np.ndarray, true: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    denom = np.linalg.norm(pred, axis=1) * np.linalg.norm(true, axis=1)
    return (pred * true).sum(1) / np.maximum(denom, eps)


def bootstrap_indices(n: int, seed: int = BOOT_SEED, n_boot: int = N_BOOT) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _sign_p(boot: np.ndarray) -> float:
    n = len(boot)
    p = 2.0 * min((1 + int((boot <= 0).sum())) / (n + 1),
                  (1 + int((boot >= 0).sum())) / (n + 1))
    return float(min(p, 1.0))


def bootstrap_ci(values: np.ndarray, indices: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    boot = values[indices].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "mean": float(values.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "ci_half_width": float((hi - lo) / 2),
        "ci_width": float(hi - lo),
    }


def paired_contrast(a: np.ndarray, b: np.ndarray, indices: np.ndarray) -> dict:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    boot = d[indices].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "mean_diff": float(d.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "ci_half_width": float((hi - lo) / 2),
        "p_two_sided": _sign_p(boot),
        "n_boot": len(boot),
    }


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())
