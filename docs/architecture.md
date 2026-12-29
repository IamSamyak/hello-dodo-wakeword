# Architecture and upstream compatibility

Dodo is trained as an openWakeWord-compatible binary classifier over openWakeWord's shared Google speech-embedding frontend. The project pins `openwakeword==0.6.0`; the official upstream training implementation defines `openwakeword.train.Model` with the DNN/RNN classifier and exports an ONNX classifier. This repository uses that `Model` architecture and upstream `AudioFeatures` embedding implementation, with its own resumable loop and evaluation so the configured step count, checkpoint cadence, and validation duration are explicit.

The default input is a two second, 16 kHz, mono clip. `AudioFeatures.embed_clips` produces the embedding sequence; the default classifier input is `[batch, 16, 96]`. Export is a classifier-only ONNX graph. At runtime, openWakeWord's Python `Model` applies its shared mel/embedding frontend, maintains the rolling 16 embedding frames, and invokes the Dodo classifier.

The upstream repository at `https://github.com/dscripka/openWakeWord` currently describes v0.6.0 and uses the public `AudioFeatures`, `Model`, `export_model`, and `openwakeword.model.Model` APIs. openWakeWord accepts 16 kHz signed 16-bit PCM, recommends 80 ms frame multiples (1,280 samples), and yields per-frame scores. The training guide follows the upstream synthetic-positive + adversarial-negative + background augmentation method, but keeps local scripts inspectable and checkpointable.

Piper is separate from openWakeWord. The generator is pinned to the user-identified legacy flat-layout revision `1a8c49bd^` for `from generate_samples import generate_samples`; its trained voice checkpoint and matching config stay in Drive and are never committed. Colab installs `piper-train==1.0.0` with `--no-deps` because the sample generator deserializes VITS model classes from it; `piper-phonemize-cross==1.2.1` provides the compatible phonemizer import without invoking the old training package's incompatible resolver. Piper output from one checkpoint is synthetic coverage, not an estimate of real speaker diversity. Human recordings from multiple consenting speakers and actual phone conditions are necessary before making performance claims.

## Known limitations

- Exact behavior of the pinned Piper generator and the T4 installation must be confirmed in Colab; Windows is not the training target.
- The current hard negatives are generated phrase clips. A substantial licensed, continuous background corpus is needed to estimate false positives per hour credibly.
- Speaker metadata is honored by the provided split utility, but generated clips do not have verified individual speaker labels. Human contributors should receive stable IDs before splitting.
- Training completion and synthetic validation do not imply production readiness.
