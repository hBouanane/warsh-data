import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from good_enough import main  # noqa: E402


def test_only_a_good_trial_goes_on(tmp_path):
    f = tmp_path / "m.json"
    say = lambda per: f.write_text(json.dumps({"scores": {"per": per}}))
    assert main([str(f)]) == 1                       # none written
    say(0.1); assert main([str(f)]) == 0
    say(0.4); assert main([str(f)]) == 1
    say(float("nan")); assert main([str(f)]) == 1
