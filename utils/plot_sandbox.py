import base64
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_ORPHAN_GRACE_S = 1


@dataclass(frozen=True)
class RenderResult:
    base64_image: Optional[str] = None
    error: Optional[str] = None


def render_plot(code: str, timeout: float = 60) -> RenderResult:
    with tempfile.TemporaryDirectory(prefix="plot-") as workdir:
        work = Path(workdir)
        (work / "plot.py").write_text(code, encoding="utf-8")
        mplconfig = work / "mplconfig"
        mplconfig.mkdir()
        # A child with an empty MPLCONFIGDIR rescans every system font, about 17 s on macOS.
        font_cache = _font_cache()
        if font_cache.is_file():
            shutil.copy(font_cache, mplconfig)
        env = {
            k: v for k, v in os.environ.items() if k == "LANG" or k.startswith("LC_")
        }
        env.update(
            PATH=os.environ.get("PATH", os.defpath),
            HOME=workdir,
            MPLBACKEND="Agg",
            MPLCONFIGDIR=str(mplconfig),
        )
        child = subprocess.Popen(
            [sys.executable, "-I", __file__, str(math.ceil(timeout) + _ORPHAN_GRACE_S)],
            cwd=workdir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return RenderResult(
                error=f"Plot code timed out after {timeout:g} s and was stopped."
            )
        finally:
            _stop_group(child)
        error = work / "error.txt"
        if child.returncode != 0:
            if error.is_file():
                return RenderResult(error=error.read_text(encoding="utf-8"))
            return RenderResult(
                error=f"Plot process exited with status {child.returncode}."
            )
        figure = work / "figure.jpg"
        if not figure.is_file():
            return RenderResult(
                error="Plot code finished but left no open matplotlib figure to save."
            )
        return RenderResult(
            base64_image=base64.b64encode(figure.read_bytes()).decode("ascii")
        )


def _stop_group(child: subprocess.Popen) -> None:
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    child.wait()


def _font_cache() -> Path:
    import matplotlib
    from matplotlib.font_manager import FontManager

    return Path(matplotlib.get_cachedir(), f"fontlist-v{FontManager.__version__}.json")


def _render(orphan_timeout: str) -> None:
    import traceback

    signal.signal(signal.SIGALRM, lambda *_: os.killpg(os.getpgrp(), signal.SIGKILL))
    signal.alarm(int(orphan_timeout))
    work = Path.cwd()
    figure = work / "figure.jpg"
    try:
        import matplotlib.pyplot as plt

        source = (work / "plot.py").read_text(encoding="utf-8")
        exec(compile(source, "plot.py", "exec"), {"__name__": "__main__"})
        figure.unlink(missing_ok=True)
        if plt.get_fignums():
            plt.savefig(figure, format="jpeg", bbox_inches="tight", dpi=300)
    except Exception as e:
        lines = traceback.format_exception(type(e), e, e.__traceback__.tb_next)
        (work / "error.txt").write_text(
            "".join(lines).rstrip()[-8000:], encoding="utf-8"
        )
        sys.exit(1)


if __name__ == "__main__":
    _render(*sys.argv[1:])
