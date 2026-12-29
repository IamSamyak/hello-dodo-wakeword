"""Canonicalize incoming WAVs and write a complete CSV manifest."""
import argparse
import csv
import logging
from pathlib import Path
import shutil
from _common import ROOT, get_config, configure_logging

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dodo.yml")
    p.add_argument("--positive", action="append", default=[])
    p.add_argument("--negative", action="append", default=[])
    args = p.parse_args()
    configure_logging()
    cfg = get_config(args.config)
    background_root = Path(cfg["data"]["background"])
    if not background_root.is_absolute(): background_root = ROOT / background_root
    from dodo_wakeword.audio import load_audio, save_audio, validate_audio
    from dodo_wakeword.dataset import write_manifest
    rows = []
    negative_dirs = args.negative or [cfg["data"]["negative_train"], cfg["data"]["negative_val"], cfg["data"]["negative_test"], cfg["data"]["background_train"], cfg["data"]["background_val"], cfg["data"]["background_test"]]
    speaker_meta_path = Path(cfg["data"].get("speaker_metadata", ""))
    if speaker_meta_path and not speaker_meta_path.is_absolute(): speaker_meta_path = ROOT / speaker_meta_path
    speaker_ids = {}
    if speaker_meta_path.is_file():
        with speaker_meta_path.open(newline="", encoding="utf-8") as f:
            speaker_ids = {str(Path(row["path"])): row["speaker_id"] for row in csv.DictReader(f) if row.get("path") and row.get("speaker_id")}
    for label, dirs in (("positive", args.positive or [cfg["data"]["positive_train"], cfg["data"]["positive_val"], cfg["data"]["positive_test"]]),
                        ("negative", negative_dirs)):
        for folder in dirs:
            source = Path(folder)
            source = source if source.is_absolute() else ROOT / source
            if not source.is_dir():
                logging.warning("Dataset directory does not exist yet: %s", source)
                continue
            for wav in sorted(source.glob("*.wav")):
                audio = load_audio(wav, cfg["audio"]["sample_rate"])
                validate_audio(audio, cfg["audio"]["sample_rate"], cfg["audio"]["min_duration_seconds"], cfg["audio"]["max_duration_seconds"])
                if audio.shape[0] == 0:
                    raise ValueError(f"Empty audio: {wav}")
                # Imported human clips can be any sample rate; canonicalize atomically to PCM16 mono.
                save_audio(wav, audio, cfg["audio"]["sample_rate"])
                path_value = str(wav.relative_to(ROOT)) if wav.is_relative_to(ROOT) else str(wav)
                split_name = "test" if "test" in wav.parts else "val" if "val" in wav.parts else "train"
                source_name = "background" if background_root in wav.parents else "human" if "human" in str(wav).lower() else "synthetic"
                rows.append({"path": path_value,
                             "label": label, "source": source_name,
                             "speaker_id": speaker_ids.get(str(wav.relative_to(ROOT)) if wav.is_relative_to(ROOT) else str(wav), ""), "duration_seconds": len(audio) / cfg["audio"]["sample_rate"],
                             "sample_rate": cfg["audio"]["sample_rate"], "split": split_name})
    speaker_splits = {}
    for row in rows:
        if row["speaker_id"]:
            previous = speaker_splits.setdefault(row["speaker_id"], row["split"])
            if previous != row["split"]:
                raise ValueError(f"Speaker leakage: {row['speaker_id']} appears in {previous} and {row['split']}")
    dest = Path(cfg["data"]["root"]) / "manifest.csv"
    if not dest.is_absolute(): dest = ROOT / dest
    write_manifest(rows, dest)
    logging.info("Validated %d WAV files; manifest: %s", len(rows), dest)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
