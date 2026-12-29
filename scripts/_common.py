from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dodo_wakeword.config import load_config  # noqa: E402
from dodo_wakeword.utils import configure_logging  # noqa: E402

def get_config(path: str):
    return load_config(Path(path) if Path(path).is_absolute() else ROOT / path)
