"""Download only embed_out.weight from remote safetensors using HTTP ranges."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def fetch_range(url: str, start: int, end: int, destination: Path) -> bytes:
    expected = end - start + 1
    urls = [url, url.replace("hf-mirror.com", "huggingface.co")]
    errors = []
    for candidate in urls:
        result = subprocess.run([
            "curl", "--http1.1", "-sSL", "--fail", "--retry", "3", "--retry-all-errors",
            "--retry-delay", "15", "--connect-timeout", "20", "--range", f"{start}-{end}",
            "-o", str(destination), candidate,
        ])
        if result.returncode == 0:
            break
        errors.append(f"{candidate}: exit {result.returncode}")
    else:
        raise RuntimeError("; ".join(errors))
    data = destination.read_bytes()
    if len(data) != expected:
        raise RuntimeError(f"range {start}-{end} returned {len(data)} bytes, expected {expected}")
    return data


def download_wu(step: int, output: Path, raw_array: np.ndarray | None = None) -> None:
    url = f"https://hf-mirror.com/EleutherAI/pythia-410m/resolve/step{step}/model.safetensors"
    scratch = ROOT / "data" / "models410m" / f"step{step}"
    scratch.mkdir(parents=True, exist_ok=True)
    first = fetch_range(url, 0, 7, scratch / "wu_header_length.bin")
    header_length = struct.unpack("<Q", first)[0]
    header_bytes = fetch_range(url, 8, 8 + header_length - 1, scratch / "wu_header.json")
    header = json.loads(header_bytes)
    data_start = 8 + header_length
    if raw_array is None:
        tensor = header["embed_out.weight"]
        start, end = tensor["data_offsets"]
        raw = fetch_range(url, data_start + start, data_start + end - 1,
                          scratch / "wu_tensor.bin")
        dtype = {"F16": np.float16, "F32": np.float32}[tensor["dtype"]]
        array = np.frombuffer(raw, dtype=dtype).reshape(tensor["shape"]).astype(np.float32).T.copy()
    else:
        array = raw_array.astype(np.float32, copy=True)
    ln_info = header["gpt_neox.final_layer_norm.weight"]
    ln_start, ln_end = ln_info["data_offsets"]
    ln_raw = fetch_range(url, data_start + ln_start, data_start + ln_end - 1,
                         scratch / "wu_ln.bin")
    ln_dtype = {"F16": np.float16, "F32": np.float32}[ln_info["dtype"]]
    ln = np.frombuffer(ln_raw, dtype=ln_dtype).reshape(ln_info["shape"]).astype(np.float32)
    array *= ln[:, None]
    array -= array.mean(axis=0, keepdims=True)
    array -= array.mean(axis=1, keepdims=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, array)
    for name in ("wu_header_length.bin", "wu_header.json", "wu_tensor.bin", "wu_ln.bin"):
        path = scratch / name
        if path.exists():
            path.unlink()
    print(f"step {step}: processed W_U {array.shape} -> {output}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", type=int)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--process-existing", action="store_true",
                    help="reprocess cached raw embed_out.T without redownloading that tensor")
    args = ap.parse_args()
    for step in args.steps:
        output = ROOT / "data" / "reps_m3" / f"module3_pythia-410m_step{step}_Wu.npy"
        if args.process_existing and output.exists():
            download_wu(step, output, raw_array=np.load(output))
        elif output.exists():
            print(f"step {step}: cached W_U exists; skip", flush=True)
            continue
        else:
            download_wu(step, output)
    if args.validate:
        from src.extract import load_model
        from src.v2_common import RESULTS_V2, save_json
        rows = {}
        inputs = []
        for step in args.steps:
            path = ROOT / "data" / "reps_m3" / f"module3_pythia-410m_step{step}_Wu.npy"
            cached = np.load(path)
            model = load_model("pythia-410m", checkpoint_value=step)
            full = model.W_U.detach().cpu().numpy().astype(np.float32)
            diff = float(np.abs(cached - full).max())
            rows[str(step)] = {"shape": list(cached.shape), "max_abs_diff": diff,
                               "array_equal": bool(np.array_equal(cached, full)),
                               "passed": bool(diff < 1e-6)}
            assert diff < 1e-6, f"W_U mismatch at step {step}: {diff}"
            inputs.append(path)
            del model
        save_json(RESULTS_V2 / "wu_validation.json", {
            "config": {"model": "pythia-410m", "method": "HTTP-range tensor, final-LN folding and two-axis centering vs full TransformerLens checkpoint",
                       "tolerance": 1e-6},
            "steps": rows, "passed": True}, input_paths=inputs)
        print("W_U validation passed (<1e-6)", flush=True)


if __name__ == "__main__":
    main()
