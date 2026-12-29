"""Train a binary Dodo detector over upstream openWakeWord embeddings."""
import argparse
import logging
import random
from pathlib import Path
import numpy as np
from _common import ROOT, get_config, configure_logging

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dodo.yml")
    p.add_argument("--steps", type=int)
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()
    configure_logging()
    cfg = get_config(args.config)
    import torch
    from openwakeword.train import Model
    device_request = cfg["training"]["device"]
    if device_request == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU training was requested but CUDA is unavailable")
    random.seed(cfg["data"]["seed"]); np.random.seed(cfg["data"]["seed"]); torch.manual_seed(cfg["data"]["seed"])
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg["data"]["seed"])
    fdir = ROOT / cfg["data"]["features"]
    pos = np.load(fdir / "positive_train.npy", mmap_mode="r")
    neg = np.load(fdir / "negative_train.npy", mmap_mode="r")
    pv = np.load(fdir / "positive_val.npy", mmap_mode="r")
    nv = np.load(fdir / "negative_val.npy", mmap_mode="r")
    # Upstream Model is the binary classifier architecture exported by openWakeWord.
    model = Model(n_classes=1, input_shape=pos.shape[1:], model_type=cfg["training"]["model_type"], layer_dim=cfg["training"]["layer_size"])
    model.to(model.device)
    steps = args.steps or int(cfg["training"]["steps"])
    output = ROOT / cfg["paths"]["output"]
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "dodo_checkpoint.pt"
    start = 0
    if checkpoint.exists() and cfg["training"].get("resume", True) and not args.no_resume:
        state = torch.load(checkpoint, map_location=model.device, weights_only=False)
        model.model.load_state_dict(state["model"]); model.optimizer.load_state_dict(state["optimizer"])
        start = int(state["step"])
        logging.info("Resuming from step %d", start)
    batch = int(cfg["training"]["batch_size_per_class"])
    xval = np.concatenate([pv, nv]); yval = np.concatenate([np.ones(len(pv)), np.zeros(len(nv))]).astype(np.float32)
    xval_t = torch.from_numpy(np.asarray(xval, dtype=np.float32)).to(model.device)
    yval_t = torch.from_numpy(yval).to(model.device)
    loss_fn = torch.nn.functional.binary_cross_entropy
    model.model.train()
    for step in range(start, steps):
        pi = np.random.randint(0, len(pos), min(batch, len(pos)))
        ni = np.random.randint(0, len(neg), min(batch, len(neg)))
        x = torch.from_numpy(np.concatenate([pos[pi], neg[ni]]).copy()).to(model.device)
        y = torch.from_numpy(np.concatenate([np.ones(len(pi)), np.zeros(len(ni))]).astype(np.float32)[:, None]).to(model.device)
        # Increase negative penalty smoothly, capped at configured maximum.
        weight = min(float(cfg["training"]["max_negative_weight"]), 1.0 + (step / max(1, steps - 1)) * float(cfg["training"]["max_negative_weight"]))
        pred = model.model(x)
        weights = torch.where(y > .5, torch.ones_like(y), torch.full_like(y, weight))
        loss = (loss_fn(pred, y, reduction="none") * weights).mean()
        model.optimizer.zero_grad(set_to_none=True); loss.backward(); model.optimizer.step()
        if (step + 1) % 100 == 0:
            logging.info("step=%d/%d loss=%.6f", step + 1, steps, loss.item())
        if (step + 1) % int(cfg["training"]["checkpoint_every"]) == 0:
            torch.save({"step": step + 1, "model": model.model.state_dict(), "optimizer": model.optimizer.state_dict(), "seed": cfg["data"]["seed"]}, checkpoint)
        if (step + 1) % 500 == 0:
            model.model.eval()
            with torch.no_grad():
                vp = model.model(xval_t).squeeze(-1)
                recall = ((vp >= .5) & (yval_t == 1)).sum().item() / max(1, (yval_t == 1).sum().item())
                logging.info("validation recall@0.5=%.4f", recall)
            model.model.train()
    model.model.eval()
    torch.save({"step": steps, "model": model.model.state_dict(), "optimizer": model.optimizer.state_dict(), "seed": cfg["data"]["seed"]}, checkpoint)
    torch.save(model.model.state_dict(), output / "dodo_state_dict.pt")
    np.savez(output / "training_validation.npz", scores=model.model(xval_t).detach().cpu().numpy().squeeze(), labels=yval)
    logging.info("Training completed; this is not a production readiness claim. Checkpoint: %s", checkpoint)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
