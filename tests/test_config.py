from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dodo_wakeword.config import load_config

def test_project_config_loads():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "dodo.yml")
    assert cfg["project"]["name"] == "dodo"
    assert cfg["audio"]["sample_rate"] == 16000
    assert cfg["training"]["steps"] == 20000

