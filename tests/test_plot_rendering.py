import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from methods.agents import plotting_agent
from utils import llm, paper_banana_utils, plot_sandbox
from utils.paper_banana_utils import execute_plot_code_worker
from utils.plot_sandbox import RenderResult, render_plot


def stopped(pid, within=5):
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        stat = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()
        if not stat or stat.startswith("Z"):
            return True
        time.sleep(0.05)
    return False


def bar_chart(k):
    return f"""```python
import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar([f"M{{i}}" for i in range({k + 2})], np.linspace(1, {k + 5}, {k + 2}), color="C{k}")
ax.set_title("Figure {k}")
plt.tight_layout()
```"""


def test_concurrent_renders_match_sequential_renders():
    codes = [bar_chart(k) for k in range(5)]
    expected = [execute_plot_code_worker(code) for code in codes]
    assert all(r.base64_image for r in expected) and len(set(expected)) == 5
    for _ in range(3):
        with ThreadPoolExecutor(max_workers=5) as pool:
            renders = list(pool.map(execute_plot_code_worker, codes))
        assert [k for k in range(5) if renders[k] != expected[k]] == []


def test_plot_code_cannot_read_parent_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret")
    code = """```python
import os
import matplotlib.pyplot as plt

if os.environ.get("GEMINI_API_KEY") is not None:
    raise RuntimeError("plot code can read GEMINI_API_KEY")
plt.plot([1, 2])
```"""
    result = execute_plot_code_worker(code)
    assert result.base64_image, result.error


def test_timeout_stops_and_reaps_the_plot_and_its_helpers(monkeypatch, tmp_path):
    monkeypatch.setattr(plot_sandbox, "_ORPHAN_GRACE_S", 60)
    pids = tmp_path / "pids"
    code = f"""import os
import subprocess
helper = subprocess.Popen(["sleep", "60"])
open({str(pids)!r}, "w").write(f"{{os.getpid()}} {{helper.pid}}")
while True:
    pass
"""
    start = time.monotonic()
    result = render_plot(code, timeout=5)
    assert time.monotonic() - start < 20
    assert result.base64_image is None
    assert "timed out after 5 s" in result.error
    runner, helper = map(int, pids.read_text().split())
    with pytest.raises(ChildProcessError):
        os.waitpid(runner, os.WNOHANG)
    assert stopped(helper)


def test_timeout_survives_a_failed_group_kill(monkeypatch, tmp_path):
    def group_already_gone(pgid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "killpg", group_already_gone)
    runner = tmp_path / "runner"
    code = f"import os\nopen({str(runner)!r}, 'w').write(str(os.getpid()))\nwhile True:\n    pass"
    result = render_plot(code, timeout=3)
    assert "timed out after 3 s" in result.error
    with pytest.raises(ChildProcessError):
        os.waitpid(int(runner.read_text()), os.WNOHANG)


@pytest.mark.parametrize("ending", ["plt.plot([1, 2])", "1 / 0", "sys.exit(0)"])
def test_render_stops_helpers_however_it_ends(tmp_path, ending):
    helper = tmp_path / "helper"
    code = f"""import subprocess
import sys
import matplotlib.pyplot as plt
open({str(helper)!r}, "w").write(str(subprocess.Popen(["sleep", "60"]).pid))
{ending}
"""
    render_plot(code)
    assert stopped(int(helper.read_text()))


def test_early_exit_with_its_own_jpeg_is_a_failed_render():
    code = (
        "import sys\n"
        "import matplotlib.pyplot as plt\n"
        "plt.plot([1, 2])\n"
        "plt.savefig('figure.jpg', dpi=20)\n"
        "sys.exit(0)"
    )
    result = render_plot(code)
    assert result.base64_image is None
    assert "ended before the figure was saved" in result.error


def test_sandbox_errors_become_failed_renders(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing-python"))
    result = render_plot("import matplotlib.pyplot as plt\nplt.plot([1, 2])")
    assert result.base64_image is None
    assert "missing-python" in result.error


def test_exception_returns_its_traceback():
    result = render_plot("import matplotlib.pyplot as plt\nplt.plot([1, 2])\n1 / 0")
    assert result.base64_image is None
    assert result.error.startswith("Traceback (most recent call last):")
    assert result.error.endswith("ZeroDivisionError: division by zero")


@pytest.mark.parametrize(
    "code",
    [
        "x = 1",
        "import matplotlib.pyplot as plt\n"
        "plt.plot([1, 2])\n"
        "plt.savefig('figure.jpg', dpi=20)\n"
        "plt.close()",
    ],
)
def test_code_without_an_open_figure_is_a_failed_render(code):
    result = render_plot(code)
    assert result.base64_image is None
    assert "no open matplotlib figure" in result.error


def test_font_cache_path_matches_matplotlib():
    assert plot_sandbox._font_cache().is_file()


def test_critic_prompt_carries_the_render_error(monkeypatch):
    prompt = []

    def fake_generate(model, parts, **kwargs):
        prompt.extend(parts)
        return '{"critic_suggestions": "Stop the loop."}'

    monkeypatch.setattr(paper_banana_utils.llm, "generate", fake_generate)
    failure = RenderResult(error="Plot code timed out after 60 s and was stopped.")
    paper_banana_utils.critique_and_revise_figure(
        task_name="plot",
        raw_content="",
        description="",
        figure_desc="",
        render=failure,
        round_idx=0,
    )
    assert any(isinstance(part, str) and failure.error in part for part in prompt)


def fake_figure_steps(monkeypatch, renders, caption=lambda **kwargs: ""):
    for step in (
        "retrieve_few_shot_examples",
        "predict_figure_content",
        "style_figure_content",
    ):
        monkeypatch.setattr(plotting_agent, step, lambda **kwargs: "")
    monkeypatch.setattr(plotting_agent, "generate_figure_caption", caption)
    renders = iter(renders)
    monkeypatch.setattr(
        plotting_agent, "generate_figure_visuals", lambda **kwargs: next(renders)
    )


def test_failed_rerender_is_not_masked_by_the_previous_image(
    monkeypatch, tmp_path, capsys
):
    first = RenderResult(base64_image="first-image")
    failed = RenderResult(error="Traceback:\nZeroDivisionError: division by zero")
    critic_saw = []

    def critic(render, **kwargs):
        critic_saw.append(render)
        return "revised description", "Change the colors."

    fake_figure_steps(monkeypatch, [first, failed, failed])
    monkeypatch.setattr(plotting_agent, "critique_and_revise_figure", critic)

    result = plotting_agent.process_single_figure(
        {"figure_id": "fig1", "plot_type": "plot"}, str(tmp_path), max_critic_rounds=2
    )

    assert critic_saw == [first, failed]
    assert result["base64_img"] is None
    assert result["render_error"] == failed.error
    assert (
        "[fig1] Render failed:\n[fig1] Traceback:\n"
        "[fig1] ZeroDivisionError: division by zero"
    ) in capsys.readouterr().out


def test_failed_figure_keeps_its_error_when_captioning_would_fail(
    monkeypatch, tmp_path
):
    def caption(**kwargs):
        raise RuntimeError("caption model unavailable")

    failed = RenderResult(error="Plot code timed out after 60 s and was stopped.")
    fake_figure_steps(monkeypatch, [failed], caption=caption)

    result = plotting_agent.process_single_figure(
        {"figure_id": "fig1", "plot_type": "plot"}, str(tmp_path), max_critic_rounds=0
    )

    assert result["base64_img"] is None
    assert result["render_error"] == failed.error


@pytest.mark.xfail(
    strict=True, reason="an unparseable critique reads as no changes needed"
)
@pytest.mark.parametrize(
    "reply",
    [
        "I could not decide, sorry.",
        "[]",
        "{}",
        '{"revised_description": "Use larger bars."}',
        '{"critic_suggestions": ""}',
    ],
)
def test_an_unparseable_critique_is_a_failed_critique(monkeypatch, tmp_path, reply):
    fake_figure_steps(monkeypatch, [RenderResult(base64_image="aW1hZ2U=")])
    monkeypatch.setattr(
        paper_banana_utils.llm, "generate", lambda model, parts, **kwargs: reply
    )

    result = plotting_agent.process_single_figure(
        {"figure_id": "fig1", "plot_type": "plot"}, str(tmp_path), max_critic_rounds=2
    )

    assert [sorted(entry) for entry in result["critic_history"]] == [
        ["failed", "round"]
    ]
    assert result["critic_history"][0]["failed"].startswith("CritiqueFailed: ")
    assert result["base64_img"] == "aW1hZ2U="


@pytest.mark.xfail(strict=True, reason="the critic loop swallows a ConfigError")
def test_a_config_error_in_the_critic_reaches_the_caller(monkeypatch, tmp_path):
    def misconfigured(model, parts, **kwargs):
        raise llm.ConfigError("Missing GEMINI_API_KEY.")

    fake_figure_steps(monkeypatch, [RenderResult(base64_image="aW1hZ2U=")])
    monkeypatch.setattr(paper_banana_utils.llm, "generate", misconfigured)

    with pytest.raises(llm.ConfigError, match="GEMINI_API_KEY"):
        plotting_agent.process_single_figure(
            {"figure_id": "fig1", "plot_type": "plot"}, str(tmp_path)
        )
