"""Export the trained upstream openWakeWord classifier to ONNX opset 13."""
import argparse
import logging
from pathlib import Path
import torch
from _common import ROOT, get_config, configure_logging

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--config", default="configs/dodo.yml"); args = p.parse_args()
    configure_logging(); cfg = get_config(args.config)
    from openwakeword.train import Model
    features = ROOT / cfg["data"]["features"] / "positive_train.npy"
    import numpy as np
    shape = np.load(features, mmap_mode="r").shape[1:]
    output = ROOT / cfg["paths"]["output"]; output.mkdir(parents=True, exist_ok=True)
    state = torch.load(output / "dodo_checkpoint.pt", map_location="cpu", weights_only=False)
    classifier = Model(n_classes=1, input_shape=shape, model_type=cfg["training"]["model_type"], layer_dim=cfg["training"]["layer_size"])
    classifier.model.load_state_dict(state["model"]); classifier.model.eval()
    dest = output / "dodo.onnx"
    torch.onnx.export(classifier.model, torch.zeros((1, *shape), dtype=torch.float32), dest,
                      input_names=["features"], output_names=["dodo"], dynamic_axes={"features": {0: "batch"}, "dodo": {0: "batch"}}, opset_version=13)
    logging.info("Exported %s", dest)
    return 0

if __name__ == "__main__": raise SystemExit(main())
