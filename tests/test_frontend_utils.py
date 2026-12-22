import sys
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


@pytest.mark.parametrize(
    "outcomes, version",
    [
        (
            [
                "ACCEPTED_JUDGE_PREFERRED",
                "ACCEPTED_JUDGE_PREFERRED",
                "REJECTED_NOT_PREFERRED",
            ],
            "V2",
        ),
        (["REJECTED_GATES:compile", "INTERRUPTED"], "V0 (Initial)"),
        ([], "V0 (Initial)"),
    ],
    ids=["last_accepted", "none_accepted", "no_rounds"],
)
def test_the_demo_shows_the_last_accepted_revision(monkeypatch, outcomes, version):
    monkeypatch.syspath_prepend(str(FRONTEND))
    monkeypatch.delitem(sys.modules, "frontend_utils", raising=False)
    import frontend_utils

    worklog = {
        f"v{round}": {"round": round, "outcome": outcome}
        for round, outcome in enumerate(outcomes, 1)
    }

    assert frontend_utils.final_content_version(worklog) == version
