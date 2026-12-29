"""Check runtime dependencies and the requested Colab GPU."""
import argparse
import importlib
import logging
import platform
import sys
from _common import get_config, configure_logging

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dodo.yml")
    args = parser.parse_args()
    configure_logging()
    cfg = get_config(args.config)
    logging.info("Python %s; platform %s", sys.version.split()[0], platform.platform())
    torch = importlib.import_module("torch")
    logging.info("PyTorch %s; CUDA available=%s", torch.__version__, torch.cuda.is_available())
    if cfg["training"]["device"] == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU was explicitly requested but CUDA is unavailable; use a Colab T4 runtime")
    if torch.cuda.is_available():
        logging.info("GPU: %s", torch.cuda.get_device_name(0))
    import openwakeword
    logging.info("openWakeWord %s", getattr(openwakeword, "__version__", "installed"))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
