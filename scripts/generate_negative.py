"""Create diverse non-target TTS negatives and import licensed background WAVs."""
import argparse
import hashlib
import logging
import random
from pathlib import Path
import sys
from _common import ROOT, get_config, configure_logging

COMMON = ["hello there", "how are you", "open the door", "turn on the light", "good morning",
          "what time is it", "play some music", "thank you", "call my friend", "set a timer",
          "show me the weather", "I need some help", "let's go outside", "the dog is sleeping",
          "bring me a glass of water", "please close the window", "today is a beautiful day",
          "do the dishes", "doughnut", "doodle", "total", "photo", "go go", "no no",
          "doe", "don't do that", "go to the store", "two doors", "low dough",
          "dolly", "dora", "logo", "hello hello", "who knows", "radio", "tomorrow"]

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dodo.yml")
    parser.add_argument("--output", help="Override output folder")
    parser.add_argument("--count", type=int)
    parser.add_argument("--background-dir", help="Optional user supplied licensed WAV corpus")
    args = parser.parse_args()
    configure_logging()
    cfg = get_config(args.config)
    out = Path(args.output or cfg["data"]["negative_train"])
    out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    model = Path(cfg["paths"]["piper_model"])
    model = model if model.is_absolute() else ROOT / model
    if not model.is_file():
        raise FileNotFoundError(f"Piper model not found: {model}")
    sys.path.insert(0, str(ROOT / "vendor" / "piper-sample-generator"))
    from generate_samples import generate_samples
    target_sounds = {"dodo", "doe doe"}
    texts = [t for t in COMMON if t not in target_sounds]
    rng = random.Random(int(cfg["data"]["seed"]))
    wanted = args.count or int(cfg["data"]["negative_count"])
    existing = {p.name for p in out.glob("*.wav")}
    names = []
    for i in range(wanted * 3):
        name = hashlib.sha256(f"negative:{cfg['data']['seed']}:{i}".encode()).hexdigest()[:20] + ".wav"
        if name not in existing:
            names.append(name)
        if len(names) >= wanted:
            break
    if names:
        rng.shuffle(texts)
        generate_samples(text=[texts[i % len(texts)] for i in range(len(names))], model=str(model),
                         max_samples=len(names), batch_size=min(16, len(names)),
                         noise_scales=[0.65, 0.85], noise_scale_ws=[0.65, 0.85],
                         length_scales=[0.8, 1.0, 1.2], output_dir=str(out),
                         auto_reduce_batch_size=True, file_names=names)
    logging.info("Generated text negatives only. Supply licensed conversations, room noise, effects, music, and RIRs under %s for robust deployment evaluation.", args.background_dir or cfg["data"]["background"])
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
