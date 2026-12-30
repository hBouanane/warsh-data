import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from natural import Kept  # noqa: E402


def test_a_recording_is_kept_before_it_is_marked(tmp_path):
    kept = Kept(tmp_path)
    row = kept.add(b"sound", "1:1-1:7", "me", "audio/webm;codecs=opus")
    assert (tmp_path / row["audio"]).read_bytes() == b"sound"
    assert kept.all()[0]["wrong"] is None          # not the same as all right


def test_marks_are_kept_and_can_be_changed(tmp_path):
    kept = Kept(tmp_path)
    a = kept.add(b"1", "1:1-1:7", "me", "audio/webm")
    b = kept.add(b"2", "1:1-1:7", "me", "audio/ogg")
    assert a["id"] != b["id"]
    kept.mark(a["id"], ["1:2:1", "1:2:1"], "")
    assert Kept(tmp_path).get(a["id"])["wrong"] == ["1:2:1"]
    kept.mark(a["id"], [], "")
    assert kept.get(a["id"])["wrong"] == []
    assert kept.get(b["id"])["wrong"] is None


def test_a_name_cannot_lead_out_of_the_folder(tmp_path):
    with pytest.raises(ValueError):
        Kept(tmp_path).get("../secret")
