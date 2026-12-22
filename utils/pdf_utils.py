# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import subprocess
import json
import shutil
import subprocess
import os.path as osp
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf4llm  # type: ignore
import pymupdf  # type: ignore
import numpy as np
import cv2
from pypdf import PdfReader  # type: ignore

from utils import llm
from utils.latex_checks import Problem, bibtex_problems, pdflatex_problems


def load_paper(pdf_path, num_pages=None, min_size=100):
    try:
        doc = pymupdf.open(pdf_path)
        if num_pages:
            doc = doc[:num_pages]
        text = ""
        for page in doc:
            text += page.get_text()
        if len(text) < min_size:
            raise Exception("Text too short")
    except Exception as e:
        print(f"Error with pymupdf, falling back to pypdf: {e}")
        reader = PdfReader(pdf_path)
        if num_pages is None:
            pages = reader.pages
        else:
            pages = reader.pages[:num_pages]
        text = "".join(page.extract_text() for page in pages)
        if len(text) < min_size:
            raise Exception("Text too short")
    return text


def has_blacklist_words(text: str):
    blacklists = ["corresponding author"]
    for word in blacklists:
        if word in text.lower():
            return True
    return False


def parse_sections(json_data, output_folder=""):
    if not output_folder:
        output_folder = os.path.dirname(json_data)

    output_path = os.path.join(output_folder, "paper_sections.json")
    section_results = []

    if "abstractText" in json_data:
        abstract_data = json_data["abstractText"]["text"]
        if abstract_data.startswith("Abstract"):
            abstract_data = abstract_data[len("Abstract") :]
        section_results.append({"title": "Abstract", "content": abstract_data})

    section_data = json_data["sections"]
    for section in section_data:
        title = section["title"]["text"] if "title" in section else None

        content = ""
        for para in section["paragraphs"]:
            if has_blacklist_words(para["text"]):
                continue
            content += para["text"]

        if title:
            section_results.append({"title": title, "content": content})
        else:
            section_results[-1]["content"] += content

    with open(output_path, "w") as f:
        json.dump(section_results, f, indent=4)
        print(f"Dumped paper sections to {output_path}.")

    return section_results


papaer_text_to_reference_text_prompt_template = """
You are a specialized academic data extraction engine. Your task is to extract the "References" or "Bibliography" section from the raw text of a research paper and return it in a specific single-line string format.

### INPUT DATA
You will receive raw text extracted from a PDF. This text may contain:
- Noise (headers, footers, page numbers).
- Arbitrary line breaks (sentences broken across lines).
- The body of the paper followed by the references.

### INSTRUCTIONS
1. **Locate:** Find the start of the "References" or "Bibliography" section. Ignore all text preceding this section.
2. **Extract:** Identify individual reference entries. These typically start with bracketed numbers (e.g., [1], [2]) or bare numbers (1., 2.).
3. **Clean:** - Merge multi-line citations into a single line. 
   - Remove any page numbers or running headers that interrupt a citation.
4. **Format:** Output the citations as a single continuous string. Ensure every citation starts with its bracketed ID (e.g., `[1]`). If the source text uses `1.` format, convert it to `[1]`.

### OUTPUT FORMAT
Your output must be a single string containing ONLY the references, formatted exactly as follows:
"[1] First citation text [2] Second citation text [3] Third citation text [4] ... "

### CONSTRAINTS
- Do NOT output JSON, Markdown lists, or XML.
- Do NOT output the word "References" or "Bibliography" at the start.
- Do NOT output any conversational text (e.g., "Here are the references").
- Do NOT change the content/wording of the citation titles or authors, only clean up the whitespace.

Here is the paper text:
[PAPER CONTENT]
{paper_text}
[END PAPER CONTENT]
"""


def extract_reference_from_pdf_text(
    paper_text: str, model_name: str = "gemini-3.1-pro-preview"
) -> str:
    instructions = papaer_text_to_reference_text_prompt_template.format(
        paper_text=paper_text
    )
    return llm.generate(model_name, [instructions]).strip()


def get_paper_references_from_pdf(
    pdf_path: str, model_name: str = "gemini-3.1-pro-preview"
):
    paper_text = load_paper(pdf_path)
    return extract_reference_from_pdf_text(paper_text, model_name=model_name)


_SIDE_FILES = ("aux", "bbl", "blg", "log", "out", "brf", "toc", "lof", "lot")
_TEX_OVERRIDES = (
    "TEXINPUTS",
    "TEXMFHOME",
    "TEXMF",
    "TEXMFVAR",
    "TEXMFCONFIG",
    "BIBINPUTS",
    "BSTINPUTS",
)


@dataclass(frozen=True)
class CommandResult:
    program: Literal["pdflatex", "bibtex"]
    status: int | Literal["timeout", "not_started"]


@dataclass(frozen=True)
class CompileResult:
    commands: tuple[CommandResult, ...]
    pdf_path: str | None
    problems: tuple[Problem, ...]

    @property
    def ok(self) -> bool:
        return self.pdf_path is not None


def compile_latex(cwd, pdf_file, texfile_name="template", timeout=30) -> CompileResult:
    """Run pdflatex, bibtex, pdflatex, pdflatex. pdf_path is set only when every
    command exited 0, no log reports a blocking problem, and the final pass wrote
    the PDF. A failed compile leaves no PDF at either path."""
    directory = Path(cwd)
    source = directory / f"{texfile_name}.pdf"
    destination = Path(pdf_file)
    log, blg = (directory / f"{texfile_name}.{ext}" for ext in ("log", "blg"))
    for path in (
        source,
        destination,
        *(directory / f"{texfile_name}.{ext}" for ext in _SIDE_FILES),
    ):
        path.unlink(missing_ok=True)

    env = {
        name: value for name, value in os.environ.items() if name not in _TEX_OVERRIDES
    }
    # TeX wraps log lines at 79 columns by default, which splits a long cite key
    # out of the warning that names it.
    env["max_print_line"] = "10000"
    latex = ["pdflatex", "-interaction=nonstopmode", f"{texfile_name}.tex"]
    commands = (latex, ["bibtex", texfile_name], latex, latex)

    runs, problems = [], []
    for index, command in enumerate(commands):
        program = command[0]
        for stale in (source, log) if program == "pdflatex" else (blg,):
            stale.unlink(missing_ok=True)
        try:
            completed = subprocess.run(
                command,
                cwd=directory,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired:
            runs.append(CommandResult(program, "timeout"))
            problems.append(
                Problem(
                    "compile", "timeout", f"{program} did not finish within {timeout}s"
                )
            )
            break
        except OSError as error:
            runs.append(CommandResult(program, "not_started"))
            problems.append(
                Problem(
                    "compile", "tool_unavailable", f"could not start {program}: {error}"
                )
            )
            break
        runs.append(CommandResult(program, completed.returncode))
        if program == "pdflatex":
            found = pdflatex_problems(
                _read(log) or completed.stdout, final=index == len(commands) - 1
            )
        else:
            found = bibtex_problems(_read(blg))
        if completed.returncode != 0 and not found:
            output = (completed.stderr.strip() or completed.stdout.strip()).splitlines()
            kind = "latex_error" if program == "pdflatex" else "bibtex_error"
            message = f"{program} exited with status {completed.returncode}"
            found = (
                Problem(
                    "compile", kind, f"{message}: {output[-1]}" if output else message
                ),
            )
        problems.extend(found)

    if len(runs) == len(commands) and not problems:
        if source.is_file() and source.stat().st_size > 0:
            if source.resolve() != destination.resolve():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(source, destination)
            return CompileResult(tuple(runs), str(destination), ())
        problems.append(
            Problem(
                "compile", "no_pdf", f"the final pdflatex pass wrote no {source.name}"
            )
        )
    source.unlink(missing_ok=True)
    destination.unlink(missing_ok=True)
    problems = tuple(dict.fromkeys(problems))
    print(f" >> {texfile_name}.tex failed to compile:")
    for problem in problems[:5]:
        print(f"    {problem}")
    return CompileResult(tuple(runs), None, problems)


def _read(path: Path) -> str:
    return path.read_text(errors="replace") if path.exists() else ""


def pdf_to_grid_images(pdf_path, output_dir, scale=2.0):
    """Converts a PDF to 2x2 grid images of its pages.
    Returns a list of paths to the generated grid images.
    """
    doc = pymupdf.open(pdf_path)
    os.makedirs(output_dir, exist_ok=True)

    mat = pymupdf.Matrix(scale, scale)
    pixmaps = []
    for page in doc:
        pix = page.get_pixmap(matrix=mat)
        pixmaps.append(pix)

    grid_image_paths = []

    for i in range(0, len(pixmaps), 4):
        chunk = pixmaps[i : i + 4]

        img_list = []
        for pix in chunk:
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.h, pix.w, pix.n
            )
            img_list.append(img)

        while len(img_list) < 4:
            ref_img = img_list[0]
            white_img = np.ones_like(ref_img) * 255
            img_list.append(white_img)

        row1 = np.hstack((img_list[0], img_list[1]))
        row2 = np.hstack((img_list[2], img_list[3]))
        grid = np.vstack((row1, row2))

        grid_path = os.path.join(output_dir, f"grid_{i//4 + 1}.png")
        grid_bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
        cv2.imwrite(grid_path, grid_bgr)

        grid_image_paths.append(grid_path)

    return grid_image_paths
