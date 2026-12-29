# Dataset guide

## Layout and manifest

Place positive clips in `data/positive/train`, `data/positive/val`, and `data/positive/test`; place non-wake clips in the corresponding `data/negative/` folders. Split licensed background WAVs into `data/background/train`, `val`, and `test`; only train background is used as augmentation noise. Scripts write `data/manifest.csv` with path, binary label, source, speaker identifier, duration, sample rate, and split. Audio is normalized to mono 16 kHz PCM WAV during preparation. The training code uses deterministic clip duration and seeded augmentation.

Piper can create a configurable number of clips per split. The configured LibriTTS R medium voice model is a multispeaker synthetic resource, but generated output remains synthetic and should not be counted as a human recording. For additional voices, supply each voice checkpoint and its matching JSON, and generate separate batches with `scripts/generate_positive.py --model ... --config-json ... --output ...`; keep the batches under distinct folders and merge their manifests deliberately.

## Human collection

Collect several dozen consenting speakers where practical, including different US English accents, genders, ages, vocal pitches, speaking rates, and phone models. Ask each speaker for repeated natural standalone “Dodo” utterances without a leading “Hey”; vary distance, orientation, rooms, and ordinary background noise. Keep speaker IDs, device, room, distance, and take IDs. Add `path,speaker_id` rows to `data/speaker_metadata.csv`, using the same path strings as the generated `data/manifest.csv`. `prepare_dataset.py` fails if a known speaker appears in multiple splits. Split by speaker before augmentation so one person cannot leak across train, validation, and test. Keep a locked test set untouched until final comparisons. Obtain consent and document retention and deletion requests.

## Negative examples and licensing

Hard negatives should include short similar-sounding words and phrases, but never the actual wake phrase. The provided TTS list is a starting point, not sufficient background coverage. For long-form background material, document source URL, license, download date, and any required attribution. Candidate sources include Mozilla Common Voice for speech (follow its current dataset license/terms), Freesound recordings filtered to licenses that allow the intended use, and public research corpora such as DiPCo when access and terms permit. Do not commit or redistribute downloaded audio unless its license allows that. Include room tone, traffic, fans, keyboard sounds, television/radio-like audio only from sources cleared for this use, plus long continuous conversations. Audit speech transcripts/searchable metadata for “Dodo” and remove any actual target occurrences from the negative pool.

For manually curated public URLs, copy `docs/background_sources.example.csv`, add the source URL, filename, license, attribution, and optional SHA256, then run `python scripts/download_background.py --sources path/to/sources.csv`. Downloads resume through `.part` files and existing files are preserved. Some corpora require registration or disallow automated downloads; those must be acquired using their published process and placed under `data/background`. Keep a several-hour held-out continuous negative set for useful false-positive/hour measurements.
