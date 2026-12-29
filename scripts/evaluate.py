"""Evaluate the trained classifier and select/report candidate thresholds."""
import argparse
import json
import logging
from pathlib import Path
import numpy as np
from _common import ROOT, get_config, configure_logging

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dodo.yml")
    p.add_argument("--false-positive-hours", type=float)
    args = p.parse_args()
    configure_logging()
    cfg = get_config(args.config)
    from dodo_wakeword.metrics import threshold_metrics
    import torch
    output = ROOT / cfg["paths"]["output"]
    state = torch.load(output / "dodo_checkpoint.pt", map_location="cpu", weights_only=False)
    from openwakeword.train import Model
    fdir = ROOT / cfg["data"]["features"]
    pos_path, neg_path = fdir / "positive_test.npy", fdir / "negative_test.npy"
    is_test_holdout = pos_path.is_file() and neg_path.is_file()
    if not is_test_holdout:
        pos_path, neg_path = fdir / "positive_val.npy", fdir / "negative_val.npy"
        logging.warning("No test feature pair found; evaluating validation data, not a final held-out test set")
    pos = np.load(pos_path); neg = np.load(neg_path)
    model = Model(n_classes=1, input_shape=pos.shape[1:], model_type=cfg["training"]["model_type"], layer_dim=cfg["training"]["layer_size"])
    model.model.load_state_dict(state["model"]); model.model.eval()
    with torch.no_grad():
        ps = model.model(torch.from_numpy(np.asarray(pos, dtype=np.float32))).numpy().reshape(-1)
        ns = model.model(torch.from_numpy(np.asarray(neg, dtype=np.float32))).numpy().reshape(-1)
    hours = args.false_positive_hours or float(cfg["evaluation"]["false_positive_audio_hours"])
    # For short negative utterance sets, the configured denominator is not hours of observed audio;
    # compute an honest duration estimate from manifest clips instead.
    manifest = __import__("dodo_wakeword.dataset", fromlist=["read_manifest"]).read_manifest(ROOT / cfg["data"]["root"] / "manifest.csv")
    eval_split = "test" if is_test_holdout else "val"
    observed = sum(min(float(r["duration_seconds"]), float(cfg["audio"]["clip_seconds"]))
                   for r in manifest if r["label"] == "negative" and r["split"] == eval_split) / 3600
    if observed > 0:
        hours = observed
    rows = [threshold_metrics(ps, ns, float(t), hours) for t in cfg["evaluation"]["thresholds"]]
    candidates = [r for r in rows if r["false_positives_per_hour"] <= cfg["training"]["target_false_positives_per_hour"]
                  and r["recall"] >= cfg["training"]["target_recall"]]
    chosen = max(candidates, key=lambda r: r["recall"]) if candidates else max(rows, key=lambda r: r["f1"])
    report = {"model": cfg["project"]["name"], "evaluation_split": eval_split, "held_out_test_set": is_test_holdout,
              "validation_positive_clips": len(ps), "validation_negative_clips": len(ns),
              "negative_audio_hours_analyzed": hours, "target_recall": cfg["training"]["target_recall"],
              "target_false_positives_per_hour": cfg["training"]["target_false_positives_per_hour"],
              "operating_targets_met": bool(candidates),
              "selected_threshold": chosen["threshold"], "selected_metrics": chosen, "thresholds": rows,
              "detection_latency_seconds": None,
              "detection_latency_note": "Not measurable from clip-level validation labels; collect onset timestamps and streaming phone recordings.",
              "production_ready": False, "notes": "Each negative clip is scored as one fixed-duration example. Use segmented continuous background recordings and event-level scoring before interpreting field false-positive rates."}
    dest = output / "evaluation_report.json"
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logging.info("Evaluation report: %s; candidate threshold %.3f; recall %.3f; FP/h %.3f", dest, chosen["threshold"], chosen["recall"], chosen["false_positives_per_hour"])
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
