import json
from dataclasses import replace

import pytest

from methods.stage_journal import Stage, StageJournal

DRAFT = Stage(
    name="draft",
    version="1",
    inputs={},
    settings={"model": "writer"},
    outputs=("draft.tex",),
)
REVIEW = Stage(
    name="review",
    version="1",
    inputs={},
    settings={"model": "reviewer"},
    outputs=("review.md",),
    after=("draft",),
)


class SimulatedKill(BaseException):
    pass


def write(path):
    return lambda: path.write_text(f"{path.name}\n")


def test_unchanged_stage_is_reused(tmp_path):
    StageJournal(str(tmp_path), resume=False).run(DRAFT, write(tmp_path / "draft.tex"))

    assert not StageJournal(str(tmp_path), resume=True).run(
        DRAFT, write(tmp_path / "draft.tex")
    )


@pytest.mark.parametrize(
    "edit, reason",
    [
        ("output", "outputs changed or missing"),
        ("setting", "inputs, settings or version changed"),
        ("version", "inputs, settings or version changed"),
    ],
)
def test_edited_stage_reruns(tmp_path, capsys, edit, reason):
    StageJournal(str(tmp_path), resume=False).run(DRAFT, write(tmp_path / "draft.tex"))
    stage = DRAFT
    if edit == "output":
        (tmp_path / "draft.tex").write_text("edited by hand\n")
    elif edit == "setting":
        stage = replace(DRAFT, settings={"model": "another writer"})
    else:
        stage = replace(DRAFT, version="2")

    assert StageJournal(str(tmp_path), resume=True).run(
        stage, write(tmp_path / "draft.tex")
    )
    assert f" >> Running stage 'draft': {reason}\n" in capsys.readouterr().out


def test_hidden_file_in_an_output_directory_keeps_the_stage(tmp_path):
    figures = tmp_path / "figures"
    plot = Stage(name="plot", version="1", inputs={}, settings={}, outputs=("figures",))

    def draw():
        figures.mkdir()
        (figures / "plot.png").write_bytes(b"png")

    StageJournal(str(tmp_path), resume=False).run(plot, draw)
    (figures / ".DS_Store").write_bytes(b"finder")

    assert not StageJournal(str(tmp_path), resume=True).run(plot, draw)


PLOT = Stage(name="plot", version="1", inputs={}, settings={}, outputs=("figures",))


def test_run_clears_a_declared_file_and_keeps_its_sibling(tmp_path):
    figures = tmp_path / "figures"
    figures.mkdir()
    (figures / "plot.png").write_bytes(b"old png")
    (figures / "keep.svg").write_bytes(b"svg")
    listings = []

    def draw():
        listings.append(sorted(path.name for path in figures.iterdir()))
        (figures / "plot.png").write_bytes(b"png")

    StageJournal(str(tmp_path), resume=False).run(
        replace(PLOT, outputs=("figures/plot.png",)), draw
    )

    assert listings == [["keep.svg"]]


def test_rerun_clears_a_declared_directory(tmp_path):
    figures = tmp_path / "figures"
    listings = []

    def draw():
        listings.append(sorted(path.name for path in figures.rglob("*")))
        figures.mkdir(exist_ok=True)
        (figures / "plot.png").write_bytes(b"png")

    StageJournal(str(tmp_path), resume=False).run(PLOT, draw)
    (figures / "drafts").mkdir()

    assert StageJournal(str(tmp_path), resume=True).run(
        replace(PLOT, version="2"), draw
    )
    assert listings == [[], []]


def fail_replace(src, dst):
    raise OSError("simulated replace failure")


def dump_half_then_die(document, file, **kwargs):
    text = json.dumps(document, **kwargs)
    file.write(text[: len(text) // 2])
    raise SimulatedKill("simulated kill")


@pytest.mark.parametrize(
    "target, crash, error",
    [
        ("methods.stage_journal.os.replace", fail_replace, OSError),
        ("methods.stage_journal.json.dump", dump_half_then_die, SimulatedKill),
    ],
)
def test_crash_while_saving_keeps_the_committed_journal(
    tmp_path, monkeypatch, target, crash, error
):
    journal = StageJournal(str(tmp_path), resume=False)
    journal.run(DRAFT, write(tmp_path / "draft.tex"))
    journal_path = tmp_path / "stage_journal.json"
    committed = journal_path.read_bytes()
    monkeypatch.setattr(target, crash)

    with pytest.raises(error, match="simulated"):
        journal.run(REVIEW, write(tmp_path / "review.md"))

    assert journal_path.read_bytes() == committed
    assert list(json.loads(journal_path.read_bytes())["stages"]) == ["draft"]
    assert not list(tmp_path.glob(".stage_journal.*.tmp"))
    assert not StageJournal(str(tmp_path), resume=True).run(
        DRAFT, write(tmp_path / "draft.tex")
    )


def test_failed_save_reruns_the_stage_on_the_same_journal(tmp_path, monkeypatch):
    journal = StageJournal(str(tmp_path), resume=False)
    with monkeypatch.context() as patch:
        patch.setattr("methods.stage_journal.os.replace", fail_replace)
        with pytest.raises(OSError, match="simulated"):
            journal.run(DRAFT, write(tmp_path / "draft.tex"))

    assert journal.run(DRAFT, write(tmp_path / "draft.tex"))


@pytest.mark.xfail(strict=True, reason="the journal keeps no stage outcome")
def test_a_reused_stage_keeps_its_recorded_outcome(tmp_path):
    outcome = {"degraded": ["two figures were not drawn"], "details": {"drawn": 1}}

    def draft():
        (tmp_path / "draft.tex").write_text("draft\n")
        return outcome

    StageJournal(str(tmp_path), resume=False).run(DRAFT, draft)
    journal = StageJournal(str(tmp_path), resume=True)

    assert not journal.run(DRAFT, draft)
    assert journal.outcome("draft") == outcome
    assert journal.run(replace(REVIEW, version="2"), write(tmp_path / "review.md"))
    assert journal.outcome("review") == {}
