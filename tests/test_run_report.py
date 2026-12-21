import pytest


def fail_replace(src, dst):
    raise OSError("simulated replace failure")


@pytest.mark.xfail(strict=True, reason="methods.run_report does not exist")
def test_report_write_is_atomic(tmp_path, monkeypatch):
    from methods.run_report import RunReport

    report = RunReport(str(tmp_path))
    report.completed("outline", True, {})
    assert report.finish(True, 1, None) == "succeeded"
    committed = (tmp_path / "run_report.json").read_bytes()
    report.completed("literature", True, {"degraded": ["lost one"], "details": {}})
    monkeypatch.setattr("methods.run_report.os.replace", fail_replace)

    with pytest.raises(OSError, match="simulated"):
        report.finish(True, 1, None)

    assert (tmp_path / "run_report.json").read_bytes() == committed
    assert not list(tmp_path.glob(".run_report.*.tmp"))
