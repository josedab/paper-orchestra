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
import traceback
import json
import shutil
from collections.abc import Callable

from utils.pdf_utils import compile_latex, load_paper, pdf_to_grid_images
from utils import llm

from autoraters.agent_review import (
    REVIEW_AXES,
    perform_review_agentreview,
    review_score,
)

from methods.prompts.content_refinement_agent import (
    content_refinement_agent_system_prompt,
    revision_judge_system_prompt,
    revision_judge_user_prompt,
)
from methods.run_report import (
    StageOutcome,
    attach_details,
    attached_details,
    describe,
)
from methods.rewrite_gate import Rejected, gate_rewrite

JUDGE_ASKS_PER_ORDER = 3
TIES_ALLOWED_PER_ORDER = 1
DEFAULT_REVIEWER_MODEL = "gemini-3-flash-preview"
WORKLOG_FILE = "content_refinement_worklog.json"


class ReviewFailed(RuntimeError):
    pass


def _formatting_issue(entry) -> dict:
    if isinstance(entry, str):
        return {"detected_issue": entry}
    if isinstance(entry, dict) and isinstance(entry.get("detected_issue"), str):
        return entry
    raise ReviewFailed(f"a formatting issue has no text: {entry!r:.200}")


def _figure_name(entry: dict, position: int) -> str:
    for key in ("figure", "name", "id"):
        if isinstance(entry.get(key), str) and entry[key]:
            return entry[key]
    return str(position)


def _normalized_formatting_review(review) -> dict:
    if not isinstance(review, dict) or not (
        {"figure_and_tables", "other_issues"} & review.keys()
    ):
        raise ReviewFailed(
            f"the formatting review has neither figure_and_tables nor other_issues: {review!r:.200}"
        )
    normalized = dict(review)
    if "figure_and_tables" in review:
        figures = review["figure_and_tables"]
        if isinstance(figures, dict):
            figures = figures.items()
        elif isinstance(figures, list) and all(isinstance(e, dict) for e in figures):
            figures = [
                (_figure_name(entry, position), entry)
                for position, entry in enumerate(figures, 1)
            ]
        else:
            raise ReviewFailed(f"figure_and_tables is not readable: {figures!r:.200}")
        normalized["figure_and_tables"] = {
            name: _formatting_issue(entry) for name, entry in figures
        }
    if "other_issues" in review:
        other = review["other_issues"]
        if isinstance(other, str):
            other = [other]
        if not isinstance(other, list):
            raise ReviewFailed(f"other_issues is not readable: {other!r:.200}")
        normalized["other_issues"] = [_formatting_issue(entry) for entry in other]
    return normalized


def parse_judge_winner(text: str) -> str | None:
    reply = llm.parse_json(text)
    winner = reply.get("winner") if isinstance(reply, dict) else None
    if not isinstance(winner, str):
        return None
    label = winner.strip().lower().removeprefix("paper").strip()
    return {"a": "A", "b": "B", "tie": "tie"}.get(label)


def compare_versions(
    first_tex: str, second_tex: str, experimental_log: str, model_name: str
) -> str:
    return llm.generate(
        model_name,
        [
            revision_judge_user_prompt.format(
                experimental_log=experimental_log, first=first_tex, second=second_tex
            )
        ],
        system=revision_judge_system_prompt,
        temperature=0.75,
        parse=parse_judge_winner,
    )


def judge_revision(
    old_tex: str,
    new_tex: str,
    compare: Callable[[str, str], str],
    verdicts: dict | None = None,
) -> tuple[str, dict]:
    if verdicts is None:
        verdicts = {"old_first": [], "new_first": []}
    try:
        for _ in range(JUDGE_ASKS_PER_ORDER):
            verdicts["old_first"].append(
                {"A": "old", "B": "new"}.get(compare(old_tex, new_tex), "tie")
            )
            verdicts["new_first"].append(
                {"A": "new", "B": "old"}.get(compare(new_tex, old_tex), "tie")
            )
            if any(
                "old" in answers or answers.count("tie") > TIES_ALLOWED_PER_ORDER
                for answers in (verdicts["old_first"], verdicts["new_first"])
            ):
                return "REJECTED_NOT_PREFERRED", verdicts
    except llm.CallFailed as error:
        verdicts["error"] = describe(error)
        return "REJECTED_JUDGE_FAILED", verdicts
    return "ACCEPTED_JUDGE_PREFERRED", verdicts


def _model_id(model_name: str) -> str:
    return llm.parse_model(model_name).model.casefold().removeprefix("models/")


def resolve_reviewer_model(
    writer_model_name: str, reviewer_model_name: str | None
) -> str:
    if reviewer_model_name:
        return reviewer_model_name
    try:
        gemini_writer = llm.parse_model(writer_model_name).provider == "gemini"
    except llm.ConfigError:
        gemini_writer = False
    return DEFAULT_REVIEWER_MODEL if gemini_writer else writer_model_name


class ContentRefinementAgent:
    def __init__(
        self,
        experimental_log_path: str,
        citation_map_path: str,
        guidelines_path: str,
        model_name: str = "gemini-3.1-pro-preview",
        max_reflections: int = 3,
        work_dir: str = "./paper_workspace",
        reviewer_model_name: str | None = None,
    ):
        """
        Agent responsible for refining a paper by dynamically generating reviews
        and addressing feedback in a loop.
        """
        self.model_name = model_name
        self.reviewer_model_name = resolve_reviewer_model(
            model_name, reviewer_model_name
        )
        self.max_reflections = max_reflections
        self.system_prompt = content_refinement_agent_system_prompt
        self.work_dir = work_dir

        os.makedirs(self.work_dir, exist_ok=True)
        os.makedirs(
            os.path.join(self.work_dir, "pdf_screenshots", "content_refinement"),
            exist_ok=True,
        )
        os.makedirs(
            os.path.join(self.work_dir, "pdf_screenshots", "format_refinement"),
            exist_ok=True,
        )
        os.makedirs(os.path.join(self.work_dir, "peer_reviews"), exist_ok=True)
        print(f" >> Work directory: {self.work_dir}")

        self.experimental_log_path = experimental_log_path
        self.guidelines_path = guidelines_path
        self.citation_map_path = citation_map_path

        self.worklogs = {}
        self.format_worklogs = {}
        self.current_tex = ""
        self.initial_score = 0
        self.current_score = 0
        self.degradations = []
        self.reviews_failed = 0
        self.revisions_attempted = 0
        self.revisions_rejected = 0
        self.judge_independent = _model_id(model_name) != _model_id(
            self.reviewer_model_name
        )
        if not self.judge_independent:
            self._degrade(
                f"the reviewer model {self.reviewer_model_name} is also the writer model, so the judge is not independent"
            )

    def _read_file(self, path: str) -> str:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def _degrade(self, reason: str):
        print(f" >> {reason}")
        self.degradations.append(reason)

    def _get_peer_review(
        self, pdf_path: str, iteration_label: str
    ) -> tuple[dict, float]:
        """Helper to call the external reviewer."""
        print(f" >> [AgentReview] Generating feedback for {iteration_label} paper...")
        try:
            paper_text = load_paper(pdf_path=pdf_path)

            review = perform_review_agentreview(
                text=paper_text,
                model_name=self.reviewer_model_name,
            )
        except llm.ConfigError:
            raise
        except Exception as e:
            print(f" >> [Reviewer] Error generating review: {e}")
            traceback.print_exc()
            raise ReviewFailed(describe(e)) from e

        score = review_score(review, "Overall")
        if score is None:
            raise ReviewFailed(
                f"the review has no Overall from 1 to 10: {review!r:.200}"
            )
        print(f" >> [Reviewer] Score for {iteration_label}: {review['Overall']}/10")

        version_name = "v0" if iteration_label == "initial" else iteration_label
        review_path = os.path.join(
            self.work_dir, "peer_reviews", f"review_{version_name}.json"
        )
        with open(review_path, "w", encoding="utf-8") as f:
            json.dump(review, f, indent=4)

        return review, score

    def _get_formatting_review(self, pdf_path: str, iteration_label: str) -> dict:
        """Helper to call VLM for formatting feedback."""
        print(
            f" >> [VLM] Generating formatting feedback for {iteration_label} paper..."
        )
        try:
            v_num = iteration_label.split("_")[-1]
            screenshots_dir = os.path.join(
                self.work_dir, "pdf_screenshots", "format_refinement", f"v{v_num}"
            )
            image_paths = pdf_to_grid_images(pdf_path, screenshots_dir)

            guidelines = self._read_file(self.guidelines_path)

            prompt = (
                """
Analyze the provided page images of a research paper for formatting issues.
You must strictly follow the provided formatting guidelines and examples. Do not create rules based on your own assumptions or general knowledge if they are not explicitly supported by the guidelines or contradicted by the examples.

You must output the status for EVERY SINGLE figure and table found in the paper, and then list any other text content or layout issues.
Pay attention to column margins and page edges. Only report issues if a figure or table clearly overflows into the gutter or margin. Do not flag figures or tables that are simply filling the column width fully.

Formatting Guidelines:
"""
                + guidelines
                + """

Respond in JSON format with the following structure:
```json
{
  "figure_and_tables": {
    "Figure 1": {
      "detected_issue": "The figure is too wide and spills into the right margin.",
      "suggested_fix": "Use `[width=\\\\linewidth]` in `\\\\includegraphics` to scale the figure to the column width."
    },
    "Table 1": {
      "detected_issue": "None",
      "suggested_fix": "None"
    },
    # ...
  },
  "other_issues": [
    {
      "page": "Integer (page number starting from 1)",
      "element": "String ('Section x, Paragraph y' or other specific location details)",
      "detected_issue": "String describing the layout or text content issue",
      "suggested_fix": "String suggesting the fix"
    },
    # ...
  ]
}
```
"""
            )
            formatting_review = llm.generate(
                self.model_name,
                [prompt, *map(llm.Image.from_path, image_paths)],
                parse=llm.parse_json,
            )
        except llm.ConfigError:
            raise
        except Exception as e:
            print(f" >> [VLM] Error generating formatting review: {e}")
            traceback.print_exc()
            raise ReviewFailed(describe(e)) from e

        return _normalized_formatting_review(formatting_review)

    def _revise(
        self, pdf_bytes: bytes, prompt: str, repair_note: str | None = None
    ) -> dict:
        return json.loads(
            llm.generate(
                self.model_name,
                [llm.Pdf(pdf_bytes), prompt, *([repair_note] if repair_note else [])],
                system=self.system_prompt,
                parse=llm.parse_json_and_latex,
            )
        )

    def _extract_scores(self, review: dict) -> dict:
        return {
            axis: score
            for axis in REVIEW_AXES
            if (score := review_score(review, axis)) is not None
        }

    def _details(self) -> dict:
        return {
            "reviews_failed": self.reviews_failed,
            "revisions_attempted": self.revisions_attempted,
            "revisions_rejected": self.revisions_rejected,
            "revisions_accepted": sum(
                entry["outcome"].startswith("ACCEPTED")
                for entry in self.worklogs.values()
            ),
            "writer_model": self.model_name,
            "reviewer_model": self.reviewer_model_name,
            "judge_independent": self.judge_independent,
            "judge_verdicts": {
                version: {
                    "outcome": entry["outcome"],
                    "old_first": entry["judge"]["old_first"],
                    "new_first": entry["judge"]["new_first"],
                }
                for version, entry in self.worklogs.items()
                if "judge" in entry
            },
        }

    def run(self, texfile_path: str) -> str:
        try:
            return self._refine(texfile_path)
        except Exception as error:
            with open(
                os.path.join(self.work_dir, WORKLOG_FILE), "w", encoding="utf-8"
            ) as f:
                json.dump(self.worklogs, f, indent=4)
            attach_details(
                error, {**(attached_details(error) or {}), **self._details()}
            )
            raise

    def _refine(self, texfile_path: str) -> str:
        self.current_tex = self._read_file(texfile_path)
        worklog_save_path = os.path.join(self.work_dir, WORKLOG_FILE)

        context_files = {
            "guidelines": self._read_file(self.guidelines_path),
            "experimental_log": self._read_file(self.experimental_log_path),
            "citations": self._read_file(self.citation_map_path),
        }
        citation_keys = frozenset(json.loads(context_files["citations"]))

        # --- STEP 0: Initial Compilation & Baseline Review ---
        print("\n=== Initial Baseline Review ===")
        initial_pdf_path = os.path.join(self.work_dir, "initial_draft.pdf")

        with open(
            os.path.join(self.work_dir, "initial_draft.tex"), "w", encoding="utf-8"
        ) as f:
            f.write(self.current_tex)

        if not compile_latex(self.work_dir, initial_pdf_path, "initial_draft").ok:
            print(" >> Error: Initial PDF failed to compile. Cannot review.")
            return f" >> Error: Initial PDF '{initial_pdf_path}' failed to compile. Cannot review."

        v0_screenshots_dir = os.path.join(
            self.work_dir, "pdf_screenshots", "content_refinement", "v0"
        )
        print(f" >> Generating snapshots for V0...")
        pdf_to_grid_images(initial_pdf_path, v0_screenshots_dir)

        try:
            current_peer_review, self.current_score = self._get_peer_review(
                initial_pdf_path, "initial"
            )
        except ReviewFailed as error:
            current_peer_review = None
            self.reviews_failed += 1
            self._degrade(
                f"baseline review failed, so no revision was attempted: {error}"
            )
        self.initial_score = self.current_score

        final_valid_pdf_path = initial_pdf_path

        # --- Content Refinement Loop ---
        rounds = 0 if current_peer_review is None else self.max_reflections
        for i in range(rounds):
            print(f"\n=== Refinement Iteration {i+1}/{self.max_reflections} ===")
            self.revisions_attempted += 1

            cur_filename = f"refined_paper_v{i+1}"
            cur_pdf_path = os.path.join(self.work_dir, f"{cur_filename}.pdf")

            previous_log_str = (
                json.dumps(self.worklogs, indent=4) if self.worklogs else "None"
            )

            user_prompt_text = f"""
REFLECTION ITERATION {i+1}.

--- PREVIOUS ITERATION LOG ---
{previous_log_str}

--- CURRENT REVIEWER FEEDBACK (Score: {self.current_score}) ---
{json.dumps(current_peer_review, indent=2)}

--- CONFERENCE GUIDELINES ---
{context_files['guidelines']}

--- EXPERIMENTAL LOG (Data Truth) ---
{context_files['experimental_log']}

--- CITATION MAP (Reference Truth) ---
{context_files['citations']}

--- CURRENT LATEX SOURCE ---
{self.current_tex}

INSTRUCTION: 
1. Your goal is to IMPROVE the reviewer score (Current: {self.current_score}).
2. Address the 'Weaknesses' and 'Questions' in the Reviewer Feedback above.
3. Output the JSON Worklog first, then the Full Revised LaTeX.
"""

            valid_pdf_for_context = final_valid_pdf_path

            with open(valid_pdf_for_context, "rb") as f:
                pdf_bytes = f.read()

            print(" >> calling Refinement Agent...")
            try:
                parsed = self._revise(pdf_bytes, user_prompt_text)

                new_tex = parsed["latex"]
                if not new_tex:
                    self._degrade(
                        f"refinement round {i+1} stopped: the reply had no LaTeX"
                    )
                    break

                print(" >> Checking and compiling the new draft...")
                replies = [parsed]

                def repair(note):
                    replies.append(self._revise(pdf_bytes, user_prompt_text, note))
                    return replies[-1]["latex"]

                checked = gate_rewrite(
                    new_tex,
                    stage="refinement",
                    original=self.current_tex,
                    citation_keys=citation_keys,
                    cwd=self.work_dir,
                    stem=cur_filename,
                    repair=repair,
                )
                parsed = replies[-1]
                if isinstance(checked, Rejected):
                    print(f" >> {checked.outcome}. Keeping the previous version.")
                    self.revisions_rejected += 1
                    self._degrade(f"revision {i+1} was discarded: {checked.outcome}")
                    self.worklogs[f"v{i+1}"] = {
                        "round": i + 1,
                        "agent_plan": parsed["json"],
                        "outcome": checked.outcome,
                        **checked.details(),
                    }
                    with open(worklog_save_path, "w", encoding="utf-8") as f:
                        json.dump(self.worklogs, f, indent=4)
                    continue
                new_tex, cur_pdf_path = checked.tex, checked.pdf_path

                print(f" >> New PDF saved to {cur_pdf_path}")

                screenshots_dir = os.path.join(
                    self.work_dir, "pdf_screenshots", "content_refinement", f"v{i+1}"
                )
                print(f" >> Generating snapshots for v{i+1}...")
                pdf_to_grid_images(cur_pdf_path, screenshots_dir)

                judge = {
                    "writer_model": self.model_name,
                    "reviewer_model": self.reviewer_model_name,
                    "independent": self.judge_independent,
                    "old_first": [],
                    "new_first": [],
                }
                current_log_entry = {
                    "round": i + 1,
                    "agent_plan": parsed["json"],
                    "outcome": "INTERRUPTED",
                    "judge": judge,
                    "scores_before": self._extract_scores(current_peer_review),
                }
                self.worklogs[f"v{i+1}"] = current_log_entry
                outcome, _ = judge_revision(
                    self.current_tex,
                    new_tex,
                    lambda first, second: compare_versions(
                        first,
                        second,
                        context_files["experimental_log"],
                        self.reviewer_model_name,
                    ),
                    judge,
                )
                print(f" >> Judge on v{i+1}: {outcome} {judge}")
                if outcome == "REJECTED_JUDGE_FAILED":
                    self.reviews_failed += 1
                    self._degrade(
                        f"the judge failed on revision {i+1}, so the revision was not accepted: {judge['error']}"
                    )
                elif outcome.startswith("ACCEPTED"):
                    try:
                        new_review, new_score = self._get_peer_review(
                            cur_pdf_path, f"v{i+1}"
                        )
                    except ReviewFailed as error:
                        self.reviews_failed += 1
                        self._degrade(
                            f"review of revision {i+1} failed, so the revision was not accepted: {error}"
                        )
                        outcome = "REJECTED_REVIEW_FAILED"
                        current_log_entry["review_error"] = str(error)
                    else:
                        current_log_entry["scores_after"] = self._extract_scores(
                            new_review
                        )
                        self.current_tex = new_tex
                        self.current_score = new_score
                        current_peer_review = new_review
                        final_valid_pdf_path = cur_pdf_path

                current_log_entry["outcome"] = outcome
                with open(worklog_save_path, "w", encoding="utf-8") as f:
                    json.dump(self.worklogs, f, indent=4)
                if not outcome.startswith("ACCEPTED"):
                    self.revisions_rejected += 1
                    break
            except llm.ConfigError:
                raise
            except Exception as e:
                print(f" >> Error during refinement loop: {e}")
                traceback.print_exc()
                self._degrade(f"refinement round {i+1} stopped: {describe(e)}")
                break

        # End of Loop

        with open(worklog_save_path, "w", encoding="utf-8") as f:
            json.dump(self.worklogs, f, indent=4)

        # Save format v0 (baseline for formatting)
        format_v0_tex_path = os.path.join(self.work_dir, "format_candidate_v0.tex")
        with open(format_v0_tex_path, "w", encoding="utf-8") as f:
            f.write(self.current_tex)

        format_v0_screenshots_dir = os.path.join(
            self.work_dir, "pdf_screenshots", "format_refinement", "v0"
        )
        print(f" >> Generating snapshots for format v0...")
        pdf_to_grid_images(final_valid_pdf_path, format_v0_screenshots_dir)

        # --- Formatting Loop ---
        print(" >> Starting dedicated formatting loop...")
        max_formatting_loops = 1
        for fmt_i in range(max_formatting_loops):
            print(f"\n=== Formatting Iteration {fmt_i+1}/{max_formatting_loops} ===")

            try:
                formatting_review = self._get_formatting_review(
                    final_valid_pdf_path, f"fmt_loop_{fmt_i+1}"
                )
            except ReviewFailed as error:
                self.reviews_failed += 1
                self._degrade(
                    f"formatting review failed, so the formatting pass was skipped: {error}"
                )
                break

            issues = [
                *formatting_review.get("figure_and_tables", {}).values(),
                *formatting_review.get("other_issues", []),
            ]
            has_issues = any(
                issue["detected_issue"] and issue["detected_issue"].lower() != "none"
                for issue in issues
            )

            if not has_issues:
                print(" >> No critical formatting issues found. Breaking loop.")
                break

            print(" >> [VLM] Found formatting issues. Calling Gemini to fix...")

            prompt = f"""You are a LaTeX formatting expert. Your task is to fix the formatting issues identified in the feedback below.
You must STRICTLY follow the provided formatting guidelines.
CRITICAL: You are ONLY allowed to make formatting, layout, and spacing adjustments. You MUST NOT change any content, text, claims, data, or citations in the paper unless explicitly allowed by the feedback.

--- CURRENT FORMATTING FEEDBACK ---
{json.dumps(formatting_review, indent=2)}

--- CONFERENCE GUIDELINES ---
{self._read_file(self.guidelines_path)}

--- CURRENT LATEX SOURCE ---
{self.current_tex}

Output the Full Revised LaTeX only, inside a 
```latex 
paper_content
``` 
block.
"""

            try:
                raw_response = llm.generate(self.model_name, [prompt])
                if "```latex" in raw_response:
                    new_tex = raw_response.split("```latex")[1].split("```")[0].strip()
                else:
                    new_tex = raw_response.strip()

                candidate_tex_name = f"formatted_candidate_v{fmt_i+1}"
                checked = gate_rewrite(
                    new_tex,
                    stage="format",
                    original=self.current_tex,
                    citation_keys=citation_keys,
                    cwd=self.work_dir,
                    stem=candidate_tex_name,
                    repair=lambda note: llm.generate(
                        self.model_name, [prompt, note], parse=llm.parse_latex
                    ),
                )
                if isinstance(checked, Rejected):
                    print(f" >> Formatting iteration {fmt_i+1}: {checked.outcome}.")
                    self._degrade(f"formatting fix was discarded: {checked.outcome}")
                    log_entry = {"outcome": checked.outcome, **checked.details()}
                else:
                    print(f" >> Formatting iteration {fmt_i+1} passed the gates.")
                    self.current_tex = checked.tex
                    final_valid_pdf_path = checked.pdf_path
                    log_entry = {"outcome": "ACCEPTED_COMPILE_SUCCESS"}
                self.format_worklogs[f"v{fmt_i+1}"] = {
                    **log_entry,
                    "formatting_feedback": formatting_review,
                }

                format_worklog_save_path = os.path.join(
                    self.work_dir, "format_refinement_worklog.json"
                )
                with open(format_worklog_save_path, "w", encoding="utf-8") as f:
                    json.dump(self.format_worklogs, f, indent=4)

            except llm.ConfigError:
                raise
            except Exception as e:
                print(f" >> Error during formatting iteration: {e}")
                traceback.print_exc()
                self._degrade(f"formatting fix failed: {describe(e)}")

        # Save Final Output
        final_pdf_output_path = os.path.join(self.work_dir, "final_refined_paper.pdf")
        final_tex_path = os.path.join(self.work_dir, "final_refined_paper.tex")

        with open(final_tex_path, "w", encoding="utf-8") as f:
            f.write(self.current_tex)

        shutil.copy(final_valid_pdf_path, final_pdf_output_path)

        print(
            f" >> Process Complete. Final Score: {self.current_score}, Final PDF at: {final_pdf_output_path}"
        )
        self.outcome = StageOutcome(tuple(self.degradations), self._details())
        return final_pdf_output_path
