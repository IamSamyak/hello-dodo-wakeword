# Training guide

The supported execution target is Google Colab with Python 3.12, Linux x86_64, and a T4. The classifier training uses CUDA; embedding extraction uses the pinned CPU ONNX Runtime wheel. Do not run the 20,000-step job on the Windows development machine. The notebook restores optional Drive assets, checks the GPU, installs dependencies once per runtime, then runs each repository script. `configs/dodo.yml` is the single source for target phrases, paths, counts, seed, target recall, false-positive goal, negative weight cap, and step count.

Before generation, place `en_US-libritts_r-medium.pt` and its matching JSON beside each other under the configured voice path or in the Drive backup. `scripts/generate_positive.py` skips deterministic names already present. Negative and feature generation also preserve existing output unless `--overwrite` is explicitly passed to feature extraction. Checkpoint state is saved every 500 steps in `artifacts/dodo_checkpoint.pt`; `train.py` resumes that state by default. Use `--no-resume` only to begin a fresh run.

Suggested stage commands (from repository root):

```bash
python scripts/setup_environment.py
python scripts/generate_positive.py --output data/positive/train
python scripts/generate_positive.py --count 400 --output data/positive/val
python scripts/generate_negative.py --output data/negative/train
python scripts/generate_negative.py --count 1000 --output data/negative/val
python scripts/prepare_dataset.py
python scripts/generate_features.py
python scripts/train.py
python scripts/evaluate.py
python scripts/export_onnx.py
python scripts/validate_model.py
```

The evaluation report uses `test` features when both test classes are present, otherwise it warns and evaluates validation clips. Continuous false-positive/hour conclusions require the `negative_audio_hours_observed` to reflect actual held-out continuous audio. The default threshold is a candidate only. Check realistic phone recordings and collect extra hard negatives before deployment.
