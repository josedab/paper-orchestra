from concurrent.futures import ThreadPoolExecutor

import pytest

from methods.agents import plotting_agent
from utils import paper_banana_utils, plot_sandbox
from utils.paper_banana_utils import execute_plot_code_worker
from utils.plot_sandbox import RenderResult, render_plot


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


def test_infinite_loop_is_stopped_at_the_timeout(tmp_path):
    started = tmp_path / "started"
    code = f"open({str(started)!r}, 'w').close()\nwhile True:\n    pass"
    result = render_plot(code, timeout=3)
    assert started.exists()
    assert result.base64_image is None
    assert "timed out after 3 s" in result.error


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


def test_failed_rerender_is_not_masked_by_the_previous_image(
    monkeypatch, tmp_path, capsys
):
    first = RenderResult(base64_image="first-image")
    failed = RenderResult(error="Traceback:\nZeroDivisionError: division by zero")
    renders = iter([first, failed, failed])
    critic_saw = []

    def critic(render, **kwargs):
        critic_saw.append(render)
        return "revised description", "Change the colors."

    for step in (
        "retrieve_few_shot_examples",
        "predict_figure_content",
        "style_figure_content",
        "generate_figure_caption",
    ):
        monkeypatch.setattr(plotting_agent, step, lambda **kwargs: "")
    monkeypatch.setattr(
        plotting_agent, "generate_figure_visuals", lambda **kwargs: next(renders)
    )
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
