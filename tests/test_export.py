"""Only structured measurements and digests can enter a pilot evidence release."""
import runpy
from pathlib import Path
import pytest


extract = runpy.run_path(str(Path(__file__).parents[1] / "scripts/export_pilot.py"))["extract"]


def test_private_text_and_digest():
    records = [
        dict(event="prompt",content="private prompt"),
        dict(event="response",time="a",raw="raw action",tool_calls=[]),
        dict(event="episode",time="b",experiment=1,group=0,index=0,cached=False),
    ]
    scores, trace = extract(records)
    assert scores == [records[-1]]
    assert "private" not in repr(trace) and "raw action" not in repr(trace)
    assert len(trace[0]["action_sha256"]) == 64
    with pytest.raises(ValueError):
        extract([dict(records[-1],unreviewed="private")])
