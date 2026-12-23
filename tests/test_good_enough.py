import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from good_enough import main  # noqa: E402


def test_only_a_good_trial_goes_on(tmp_path):
    f = tmp_path / "m.json"
    say = lambda per, listens: f.write_text(json.dumps(
        {"scores": {"per": per, "listens": listens}}))
    assert main([str(f)]) == 1                       # none written
    say(0.2, 0.6); assert main([str(f)]) == 0
    say(0.4, 0.6); assert main([str(f)]) == 1
    say(0.2, 0.3); assert main([str(f)]) == 1
    say(float("nan"), 0.6); assert main([str(f)]) == 1
