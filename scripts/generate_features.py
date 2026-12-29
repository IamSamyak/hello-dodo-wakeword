"""Extract openWakeWord speech embeddings for training and validation WAVs."""
import argparse
import logging
import numpy as np
from pathlib import Path
from _common import ROOT, get_config, configure_logging

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dodo.yml")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    configure_logging()
    cfg = get_config(args.config)
    import torch
    if cfg["training"]["device"] == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU feature generation requested but CUDA is unavailable")
    from dodo_wakeword.audio import load_audio
    from dodo_wakeword.augmentation import augment
    from dodo_wakeword.dataset import read_manifest
    from openwakeword.utils import AudioFeatures
    manifest = read_manifest(ROOT / cfg["data"]["root"] / "manifest.csv")
    feature_dir = ROOT / cfg["data"]["features"]
    feature_dir.mkdir(parents=True, exist_ok=True)
    # The pinned onnxruntime wheel is CPU-only; classifier training still uses CUDA/T4.
    logging.info("Using CPU ONNX Runtime for shared embedding extraction; the classifier training stage uses CUDA/T4")
    frontend = AudioFeatures(device="cpu", ncpu=1)
    grouped = {f"{label}_{split}": [] for label in ("positive", "negative") for split in ("train", "val", "test")}
    for row in manifest:
        label = "positive" if row["label"] == "positive" else "negative"
        split = row["split"] if row["split"] in {"train", "val", "test"} else "train"
        grouped[f"{label}_{split}"].append(row["path"])
    background_root = Path(cfg["data"]["background_train"])
    if not background_root.is_absolute(): background_root = ROOT / background_root
    background_paths = sorted(background_root.glob("*.wav"))
    background_audio = [load_audio(path, 16000) for path in background_paths]
    for name, paths in grouped.items():
        output = feature_dir / f"{name}.npy"
        if output.exists() and not args.overwrite:
            logging.info("Keeping existing %s", output)
            continue
        if not paths:
            if name.endswith("_test"):
                logging.info("No optional test data found for %s", name)
                continue
            raise ValueError(f"No clips found for {name}; generate/import data first")
        vectors = []
        for i, path in enumerate(paths, 1):
            full = Path(path)
            full = full if full.is_absolute() else ROOT / full
            wav = load_audio(full, 16000)
            target = int(cfg["audio"]["clip_seconds"] * 16000)
            if len(wav) > target:
                wav = wav[:target]
            else:
                wav = np.pad(wav, (0, target - len(wav)))
            pcm = np.asarray(np.clip(wav * 32767, -32768, 32767), dtype=np.int16)
            embedding = frontend.embed_clips(pcm[None, :], batch_size=1)[0]
            vectors.append(np.asarray(embedding, dtype=np.float32))
            if name.endswith("_train"):
                rng = np.random.default_rng(int(cfg["data"]["seed"]) + i)
                for _ in range(int(cfg["training"]["augmentation_rounds"])):
                    noise = background_audio[int(rng.integers(len(background_audio)))] if background_audio else None
                    changed = augment(wav, rng, noise=noise, target_samples=target)
                    pcm_changed = np.asarray(np.clip(changed * 32767, -32768, 32767), dtype=np.int16)
                    aug_embedding = frontend.embed_clips(pcm_changed[None, :], batch_size=1)[0]
                    vectors.append(np.asarray(aug_embedding, dtype=np.float32))
            if i % 100 == 0:
                logging.info("%s: embedded %d/%d", name, i, len(paths))
        arr = np.asarray(vectors, dtype=np.float32)
        np.save(output, arr)
        logging.info("Saved %s shape=%s", output, arr.shape)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
