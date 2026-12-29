# Dodo wake word training

This repository builds an openWakeWord-compatible `dodo.onnx` classifier for the standalone English US wake word “Dodo” (with the “doe doe” phonetic variation). Training runs on Google Colab T4; the Windows development laptop is for source changes and Git only.

## Repository workflow

1. Clone this repository on the development machine and make code/config/documentation changes locally.
2. Keep WAVs, Piper weights, checkpoints, features, credentials, and Drive data outside Git. `.gitignore` excludes these by default.
3. Review changes, commit, and push:

```powershell
git status
git add README.md .gitignore requirements.txt pyproject.toml configs scripts src tests docs notebooks artifacts
git commit -m "Build Dodo wake word training pipeline"
git push -u origin main
```

4. Open `notebooks/dodo_training_colab.ipynb` in Colab, select a T4 GPU, set its `REPO_URL`, and run the stages in order. It pulls the latest repository and uses a separate `MyDrive/HelloDodo-Wakeword-Training` folder.
5. Google Drive stores voice models, audio, features, checkpoints, reports, and final ONNX. The existing `HelloDodo-Wakeword-Backup` is only read as a source for missing voice assets and clearly identified positive folders. The notebook does not overwrite it.

For later Colab sessions, rerun the notebook. Its training command resumes `artifacts/dodo_checkpoint.pt`; generated filenames and existing features are preserved. To retrieve the model, download `dodo.onnx`, `model_metadata.json`, and `evaluation_report.json` from the Drive training folder after reviewing the evaluation. Keep a copy of the runtime config and commit only source/config changes to Git.

## Local development

Python 3.12 is supported for the project code. The complete Piper/openWakeWord/Torch training stack is intended for Colab Linux. Install test/development dependencies in a virtual environment and run `python -m pytest`. Do not launch the configured 20,000-step training job on Windows.

## Pipeline

Stages are implemented in `scripts/`: environment check, positive/negative generation, WAV preparation, feature generation, training/resume, threshold evaluation, ONNX export, and ONNX validation. Configuration lives in `configs/dodo.yml`; the notebook writes an equivalent runtime config with all data/output paths redirected to Drive.

The positive generator uses the upstream Piper sample generator at the compatibility revision `1a8c49bd^` and the LibriTTS R medium multispeaker checkpoint. This improves synthetic variation but does not replace diverse human recordings. Add licensed background audio and real consenting speaker recordings before using the evaluation to make deployment decisions. See [dataset guidance](docs/dataset_guide.md), [training details](docs/training_guide.md), and [Android integration](docs/android_integration.md).

## Dependency choices

- `openwakeword==0.6.0`: upstream shared feature extraction, classifier architecture, and inference API; Python requirement includes 3.12. Colab installs it with `--no-deps` because the package's Linux dependency list includes unused `tflite-runtime`; this project uses its ONNX APIs and pins the required dependencies separately.
- Piper generator cloned by the notebook and checked out at the legacy flat-layout revision `1a8c49bd^`, required by `from generate_samples import generate_samples`; newer package layout is incompatible with that import. The clone is ignored by Git.
- `piper-phonemize-cross==1.2.1`: known working Python 3.12 phonemizer distribution.
- `piper-train==1.0.0` is installed in Colab with `--no-deps` solely because Piper's generator deserializes model classes from that package. This avoids its stale phonemizer dependency resolver; `piper-phonemize-cross` supplies the compatible `piper_phonemize` module.
- NumPy 1.26.4 and SciPy 1.15.2: compatible numerical/audio stack for Python 3.12 and openWakeWord training.
- ONNX 1.17.0 / ONNX Runtime 1.20.1: pinned exporter/runtime pair; the exported classifier uses opset 13. Colab's PyTorch CUDA build is retained for T4 classifier training.

Exact dependency installation and the legacy Piper import still need a Colab run because local Windows is not the supported execution environment. See [architecture and limitations](docs/architecture.md).
