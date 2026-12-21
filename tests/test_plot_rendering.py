from concurrent.futures import ThreadPoolExecutor

import pytest

from utils.paper_banana_utils import execute_plot_code_worker


def bar_chart(k):
    return f"""```python
import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar([f"M{{i}}" for i in range({k + 2})], np.linspace(1, {k + 5}, {k + 2}), color="C{k}")
ax.set_title("Figure {k}")
plt.tight_layout()
```"""


@pytest.mark.xfail(strict=True, reason="renders share pyplot state across threads")
def test_concurrent_renders_match_sequential_renders():
    codes = [bar_chart(k) for k in range(5)]
    expected = [execute_plot_code_worker(code) for code in codes]
    assert all(expected) and len(set(expected)) == 5
    for _ in range(3):
        with ThreadPoolExecutor(max_workers=5) as pool:
            renders = list(pool.map(execute_plot_code_worker, codes))
        assert [k for k in range(5) if renders[k] != expected[k]] == []


@pytest.mark.xfail(strict=True, reason="plot code runs with the pipeline's environment")
def test_plot_code_cannot_read_parent_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret")
    code = """```python
import os
import matplotlib.pyplot as plt

if os.environ.get("GEMINI_API_KEY") is not None:
    raise RuntimeError("plot code can read GEMINI_API_KEY")
plt.plot([1, 2])
```"""
    assert execute_plot_code_worker(code)
