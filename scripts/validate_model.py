"""Validate ONNX graph shape, finite outputs, and optional WAV inference."""
import argparse
import json
import logging
from pathlib import Path
import numpy as np
from _common import ROOT, get_config, configure_logging

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--config", default="configs/dodo.yml"); p.add_argument("--wav"); args = p.parse_args()
    configure_logging(); cfg = get_config(args.config)
    import onnx
    import onnxruntime as ort
    output = ROOT / cfg["paths"]["output"]; model_path = output / "dodo.onnx"
    if not model_path.is_file(): raise FileNotFoundError(model_path)
    graph = onnx.load(str(model_path)); onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]; out = session.get_outputs()[0]
    if len(inp.shape) != 3 or inp.shape[1] != 16 or inp.shape[2] != 96:
        raise ValueError(f"Unexpected classifier input shape: {inp.shape}; expected [batch,16,96]")
    x = np.zeros((1, 16, 96), dtype=np.float32)
    score = session.run(None, {inp.name: x})[0]
    if not np.isfinite(score).all(): raise ValueError("ONNX output contains non-finite values")
    result = {"onnx": str(model_path), "input": inp.shape, "output": out.shape, "silent_score": float(np.ravel(score)[0])}
    if args.wav:
        import openwakeword
        from openwakeword.model import Model
        # Runtime API owns the shared frontend and streaming frame state.
        runtime = Model(wakeword_models=[str(model_path)], inference_framework="onnx")
        prediction = runtime.predict_clip(args.wav)
        result["wav_prediction"] = prediction
    report_path = output / "evaluation_report.json"
    threshold = json.loads(report_path.read_text(encoding="utf-8")).get("selected_threshold") if report_path.exists() else cfg["evaluation"]["default_threshold"]
    (output / "model_metadata.json").write_text(json.dumps({**result, "sample_rate": 16000, "frame_samples": 1280, "model_name": "dodo", "candidate_threshold": threshold}, indent=2), encoding="utf-8")
    logging.info("Validated model: %s", result)
    return 0

if __name__ == "__main__": raise SystemExit(main())
