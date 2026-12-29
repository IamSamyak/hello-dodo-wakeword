from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dodo_wakeword.dataset import split_by_speaker

def test_split_keeps_known_speaker_together():
    rows = [{"path": f"{speaker}_{i}.wav", "speaker_id": speaker} for speaker in "abcd" for i in range(3)]
    split = split_by_speaker(rows, seed=3)
    for speaker in "abcd":
        assert len({split[f"{speaker}_{i}.wav"] for i in range(3)}) == 1
