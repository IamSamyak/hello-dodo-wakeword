"""Generate varied Piper positives with the pinned legacy generate_samples API."""
import argparse
import csv
import hashlib
import logging
import random
from pathlib import Path
import sys
from _common import ROOT, get_config, configure_logging

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dodo.yml")
    parser.add_argument("--output", help="Override destination; existing files are kept")
    parser.add_argument("--count", type=int)
    parser.add_argument("--model", help="Override Piper .pt model")
    parser.add_argument("--config-json", help="Piper matching voice JSON")
    args = parser.parse_args()
    configure_logging()
    cfg = get_config(args.config)
    seed = int(cfg["data"]["seed"])
    random.seed(seed)
    out = Path(args.output or cfg["data"]["positive_train"])
    out = out if out.is_absolute() else ROOT / out
    model = Path(args.model or cfg["paths"]["piper_model"])
    model = model if model.is_absolute() else ROOT / model
    voice_json = Path(args.config_json or cfg["paths"]["piper_config"])
    voice_json = voice_json if voice_json.is_absolute() else ROOT / voice_json
    if not model.is_file() or not voice_json.is_file():
        raise FileNotFoundError(f"Piper voice and matching JSON are required: {model}, {voice_json}")
    expected_json = Path(str(model) + ".json")
    if voice_json.resolve() != expected_json.resolve():
        raise ValueError(f"Pinned generator reads model + '.json'; expected config at {expected_json}")
    sys.path.insert(0, str(ROOT / "vendor" / "piper-sample-generator"))
    try:
        from generate_samples import generate_samples
    except ImportError as exc:
        raise RuntimeError("Pinned Piper generator import failed; run the Colab dependency setup stage") from exc
    out.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in out.glob("*.wav")}
    count = args.count or int(cfg["data"]["synthetic_positive_count"])
    candidates = []
    phrases = cfg["project"]["target_phrases"]
    for i in range(count * 3):
        phrase = phrases[i % len(phrases)]
        name = hashlib.sha256(f"{seed}:{i}:{phrase}".encode()).hexdigest()[:20] + ".wav"
        if name not in existing:
            candidates.append((phrase, name))
        if len(candidates) >= count:
            break
    if candidates:
        logging.info("Generating %d samples; phrase variants=%s", len(candidates), phrases)
        # Legacy API takes one text list and samples synthesis controls; file_names keep reruns deterministic.
        generate_samples(text=[x[0] for x in candidates], model=str(model), max_samples=len(candidates),
                         batch_size=min(16, len(candidates)), noise_scales=[0.55, 0.75, 0.95],
                         noise_scale_ws=[0.55, 0.75, 0.95], length_scales=[0.8, 0.95, 1.1, 1.2],
                         output_dir=str(out), auto_reduce_batch_size=True,
                         file_names=[x[1] for x in candidates])
    else:
        logging.info("Requested samples already exist; leaving files untouched")
    # Manifest all clips, with voice/model identity recorded honestly.
    rows = []
    import soundfile as sf
    for wav in sorted(out.glob("*.wav")):
        info = sf.info(str(wav))
        rows.append({"path": str(wav.relative_to(ROOT)) if wav.is_relative_to(ROOT) else str(wav),
                     "label": "positive", "source": "synthetic", "speaker_id": "libritts_r_medium_multi_speaker",
                     "duration_seconds": round(info.duration, 4), "sample_rate": info.samplerate,
                     "split": "test" if "test" in out.parts else "train" if "train" in out.parts else "val"})
    from dodo_wakeword.dataset import write_manifest
    write_manifest(rows, out.parent / "manifest.csv")
    logging.info("Manifest written with %d files. Piper synthesis is not equivalent to human diversity.", len(rows))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
