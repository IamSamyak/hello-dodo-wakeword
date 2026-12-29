"""Dataset manifests, validation, and leakage-aware splitting."""
from pathlib import Path
import csv
import random
import soundfile as sf

FIELDS = ["path", "label", "source", "speaker_id", "duration_seconds", "sample_rate", "split"]


def write_manifest(rows: list[dict], path: str | Path) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path: str | Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def inspect_wav(path: str | Path) -> tuple[float, int]:
    info = sf.info(str(path))
    if info.channels != 1 or info.frames <= 0:
        raise ValueError(f"Expected non-empty mono audio: {path}")
    return info.frames / info.samplerate, info.samplerate


def split_by_speaker(rows: list[dict], seed: int = 0,
                     ratios: tuple[float, float, float] = (.8, .1, .1)) -> dict[str, str]:
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1")
    groups: dict[str, list[str]] = {}
    for row in rows:
        speaker = row.get("speaker_id") or f"unknown:{row['path']}"
        groups.setdefault(speaker, []).append(row["path"])
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    result: dict[str, str] = {}
    targets = (ratios[0], ratios[0] + ratios[1])
    for i, key in enumerate(keys):
        fraction = i / max(1, len(keys))
        split = "train" if fraction < targets[0] else "val" if fraction < targets[1] else "test"
        result.update({path: split for path in groups[key]})
    return result
