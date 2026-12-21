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
import os.path as osp
import filecmp
import shutil
import traceback
import json
import time
import tqdm
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime

from methods.agents.outline_agent import OutlineAgent
from methods.agents.literature_review_agent import HybridLiteratureAgent
from methods.agents.plotting_agent import PlottingAgent
from methods.agents.section_writing_agent import SectionWritingAgent
from methods.agents.content_refinement_agent import ContentRefinementAgent
from methods.run_report import RunReport, StageFailed
from methods.stage_journal import Stage, StageJournal

from utils import llm
from utils.common_utils import (
    create_log_folder,
)


@dataclass(frozen=True)
class _PaperRun:
    base_dir: str
    latex_template_dir: str
    template_source_path: str
    guidelines_source_path: str
    materials_dir: str
    user_figures_dir: str
    idea_file_path: str
    experimental_log_file_path: str
    latex_writeup_dir: str
    latex_template_path: str
    guidelines_path: str
    figures_dir: str
    figures_info_path: str
    outline_v0_path: str
    outline_file_path: str
    literature_agent_output_dir: str
    outline_v1_path: str
    citation_map_path: str
    plotting_agent_output_dir: str
    plotting_results_path: str
    raw_draft_tex_path: str
    content_refinement_workdir: str
    refined_pdf_path: str
    final_pdf_path: str
    writer_model_name: str
    reflection_model_name: str
    research_cutoff: str
    use_plotting: bool
    plotting_model_name: str
    image_model_name: str
    plotting_max_critic_rounds: int


def _stages(run: _PaperRun):
    context = {
        "idea": run.idea_file_path,
        "experimental_log": run.experimental_log_file_path,
        "template": run.template_source_path,
        "guidelines": run.guidelines_source_path,
    }
    writer_settings = {
        "writer_model_name": run.writer_model_name,
        "research_cutoff": run.research_cutoff,
    }
    figure_stages = ("plotting",) if run.use_plotting else ()

    stages = (
        Stage(
            name="outline",
            version="1",
            inputs=context,
            settings=writer_settings,
            outputs=("outline_v0.json",),
        ),
        Stage(
            name="literature",
            version="2",
            inputs=context,
            settings=writer_settings,
            outputs=(
                "literature_agent_output/updated_template.tex",
                "literature_agent_output/references.bib",
                "literature_agent_output/citation_map.json",
                "literature_agent_output/outline_v1.json",
            ),
            after=("outline",),
        ),
        Stage(
            name="plotting",
            version="2",
            inputs={
                name: osp.join(run.materials_dir, name)
                for name in sorted(os.listdir(run.materials_dir))
                if name.endswith(".md")
            },
            settings={
                "plotting_model_name": run.plotting_model_name,
                "image_model_name": run.image_model_name,
                "plotting_max_critic_rounds": run.plotting_max_critic_rounds,
            },
            outputs=(
                "plotting_agent_output/plotting_results.json",
                "plotting_agent_output/figures",
            ),
            after=("outline",),
        ),
        Stage(
            name="sections",
            version="1",
            inputs={
                "idea": run.idea_file_path,
                "experimental_log": run.experimental_log_file_path,
                "outline": run.outline_v1_path,
                "citation_map": run.citation_map_path,
                "template": run.latex_template_path,
                "guidelines": run.guidelines_path,
                "figures": run.figures_dir,
            },
            settings={"writer_model_name": run.writer_model_name},
            outputs=("latex_writeup/raw_draft_paper.tex",),
            after=("literature", *figure_stages),
        ),
        Stage(
            name="refinement",
            version="1",
            inputs={
                "latex_writeup": run.latex_writeup_dir,
                "experimental_log": run.experimental_log_file_path,
                "citation_map": run.citation_map_path,
            },
            settings={"reflection_model_name": run.reflection_model_name},
            outputs=(
                "content_refinement_workdir/final_refined_paper.pdf",
                "content_refinement_workdir/final_refined_paper.tex",
            ),
            after=("sections", "literature", *figure_stages),
        ),
    )
    return {stage.name: stage for stage in stages}


def _is_terminal(error: BaseException) -> bool:
    return isinstance(error, StageFailed) or (
        isinstance(error, llm.CallFailed) and error.permanent
    )


def _run_stage(report: RunReport, journal: StageJournal, stage: Stage, body) -> bool:
    try:
        ran = journal.run(stage, body)
    except Exception as error:
        details = error.details if isinstance(error, StageFailed) else None
        report.failed(stage.name, error, details)
        raise
    report.completed(stage.name, ran, journal.outcome(stage.name))
    return ran


def _run_outline(run: _PaperRun):
    OutlineAgent(model_name=run.writer_model_name, cutoff_date=run.research_cutoff).run(
        idea_file=run.idea_file_path,
        experimental_log_file=run.experimental_log_file_path,
        latex_template_file=run.template_source_path,
        conference_guidelines_file=run.guidelines_source_path,
        output_filepath=run.outline_v0_path,
    )
    _check_outline(run.outline_v0_path)
    shutil.copy(run.outline_v0_path, run.outline_file_path)


_OUTLINE_SHAPE = {
    "intro_related_work_plan": {
        "introduction_strategy": {"search_directions": [object]},
        "related_work_strategy": {
            "subsections": [{"limitation_search_queries": [object]}]
        },
    },
    "section_plan": [
        {"subsections": [{"content_bullets": [str], "citation_hints": [object]}]}
    ],
    "plotting_plan": [{}],
}


def _matches_shape(value, shape) -> bool:
    if isinstance(shape, dict):
        return isinstance(value, dict) and all(
            _matches_shape(value[key], shape[key]) for key in shape if key in value
        )
    if isinstance(shape, list):
        return isinstance(value, list) and all(
            _matches_shape(item, shape[0]) for item in value
        )
    return isinstance(value, shape)


def _check_outline(path: str):
    with open(path) as f:
        outline = json.load(f)
    if not _matches_shape(outline, _OUTLINE_SHAPE):
        raise ValueError(f"{path} does not hold an outline object with object plans")


def _run_literature(run: _PaperRun):
    agent = HybridLiteratureAgent(
        idea_path=run.idea_file_path,
        experimental_log_path=run.experimental_log_file_path,
        latex_template_path=run.template_source_path,
        conference_guidelines_path=run.guidelines_source_path,
        output_dir=run.literature_agent_output_dir,
        model_name=run.writer_model_name,
        max_workers=3,
    )
    agent.run(
        outline_path=run.outline_v0_path,
        cutoff_date=run.research_cutoff,
    )
    shutil.copy(run.outline_v1_path, run.outline_file_path)
    return agent.outcome.to_json()


def _run_plotting(run: _PaperRun):
    agent = PlottingAgent(
        model_name=run.plotting_model_name,
        image_model_name=run.image_model_name,
        max_critic_rounds=run.plotting_max_critic_rounds,
    )
    agent.run(
        outline_json_path=run.outline_v0_path,
        raw_materials_dir=run.materials_dir,
        output_filepath=run.plotting_results_path,
    )
    return agent.outcome.to_json()


def _rebuild_latex_writeup(run: _PaperRun):
    os.makedirs(run.latex_writeup_dir, exist_ok=True)
    for name in os.listdir(run.latex_writeup_dir):
        path = osp.join(run.latex_writeup_dir, name)
        if path == run.raw_draft_tex_path:
            continue
        if osp.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    draft_name = osp.basename(run.raw_draft_tex_path)
    shutil.copytree(
        run.latex_template_dir,
        run.latex_writeup_dir,
        ignore=lambda directory, names: (
            {draft_name} if directory == run.latex_template_dir else set()
        ),
        dirs_exist_ok=True,
    )
    if not run.use_plotting and osp.exists(run.user_figures_dir):
        shutil.copytree(run.user_figures_dir, run.figures_dir, dirs_exist_ok=True)


def _publish_figures(run: _PaperRun):
    with open(run.plotting_results_path) as f:
        plot_results = json.load(f)
    shutil.copy(
        run.plotting_results_path, osp.join(run.base_dir, "plotting_results.json")
    )

    os.makedirs(run.figures_dir, exist_ok=True)
    figures_info = []
    for plot_obj in plot_results:
        if "image_path" in plot_obj:
            src_plot = osp.join(run.plotting_agent_output_dir, plot_obj["image_path"])
            if osp.exists(src_plot):
                for dst_dir in (run.base_dir, run.latex_writeup_dir):
                    dst_plot = osp.join(dst_dir, plot_obj["image_path"])
                    os.makedirs(osp.dirname(dst_plot), exist_ok=True)
                    shutil.copy(src_plot, dst_plot)
                figures_info.append(
                    {
                        "name": osp.basename(src_plot),
                        "caption": plot_obj.get("caption", ""),
                    }
                )

    with open(run.figures_info_path, "w") as f:
        json.dump(figures_info, f, indent=4)


def _publish_literature(run: _PaperRun):
    if not (
        osp.exists(run.outline_file_path)
        and filecmp.cmp(run.outline_v1_path, run.outline_file_path, shallow=False)
    ):
        shutil.copy(run.outline_v1_path, run.outline_file_path)
    shutil.copy(
        osp.join(run.literature_agent_output_dir, "updated_template.tex"),
        run.latex_template_path,
    )
    shutil.copy(
        osp.join(run.literature_agent_output_dir, "references.bib"),
        osp.join(run.latex_writeup_dir, "references.bib"),
    )


def _run_sections(run: _PaperRun):
    SectionWritingAgent(
        outline_path=run.outline_v1_path,
        template_path=run.latex_template_path,
        idea_path=run.idea_file_path,
        experimental_log_path=run.experimental_log_file_path,
        citation_map_path=run.citation_map_path,
        figures_info_path=run.figures_info_path,
        guidelines_path=run.guidelines_path,
        model_name=run.writer_model_name,
    ).run(output_path=run.raw_draft_tex_path)


def _run_refinement(run: _PaperRun):
    if osp.exists(run.content_refinement_workdir):
        shutil.rmtree(run.content_refinement_workdir)
    os.makedirs(run.content_refinement_workdir, exist_ok=True)
    shutil.copytree(
        run.latex_writeup_dir, run.content_refinement_workdir, dirs_exist_ok=True
    )
    for name in ("initial_draft.log", "initial_draft.pdf"):
        path = osp.join(run.content_refinement_workdir, name)
        if osp.exists(path):
            os.remove(path)

    agent = ContentRefinementAgent(
        experimental_log_path=run.experimental_log_file_path,
        citation_map_path=run.citation_map_path,
        guidelines_path=run.guidelines_path,
        model_name=run.reflection_model_name,
        max_reflections=3,
        work_dir=run.content_refinement_workdir,
    )
    refined_pdf_path = agent.run(texfile_path=run.raw_draft_tex_path)
    if not osp.exists(refined_pdf_path):
        if _draft_does_not_compile(run):
            os.remove(run.raw_draft_tex_path)
        raise RuntimeError(
            f"Content Refinement Agent failed to produce final PDF at {refined_pdf_path}!"
        )
    return agent.outcome.to_json()


def _draft_does_not_compile(run: _PaperRun):
    draft_log = osp.join(run.content_refinement_workdir, "initial_draft.log")
    draft_pdf = osp.join(run.content_refinement_workdir, "initial_draft.pdf")
    if osp.exists(draft_pdf) or not osp.exists(draft_log):
        return False
    with open(draft_log, errors="replace") as f:
        log = f.read()
    return "no output PDF file produced" in log or "No pages of output" in log


def write_single_paper(
    base_dir,
    latex_template_dir,
    idea_filename="idea_dense.md",
    experimental_log_filename="experimental_log.md",
    writer_model_name: str = "gemini-3.1-pro-preview",
    reflection_model_name: str = "gemini-3.1-pro-preview",
    research_cutoff: str = "2024-11",
    *,
    use_plotting: bool = False,
    plotting_model_name: str = "gemini-3.1-pro-preview",
    image_model_name: str = "gemini-3-pro-image-preview",
    plotting_max_critic_rounds: int = 3,
    resume: bool = False,
):
    time_log = {"Start_Time_Absolute": time.time()}
    base_dir = os.fspath(base_dir)
    latex_template_dir = os.fspath(latex_template_dir)
    research_cutoff = research_cutoff or datetime.now().strftime("%Y-%m")

    materials_dir = osp.join(base_dir, "raw_materials")
    latex_writeup_dir = osp.join(base_dir, "latex_writeup")
    figures_dir = osp.join(latex_writeup_dir, "figures")
    literature_agent_output_dir = osp.join(base_dir, "literature_agent_output")
    plotting_agent_output_dir = osp.join(base_dir, "plotting_agent_output")
    content_refinement_workdir = osp.join(base_dir, "content_refinement_workdir")
    run = _PaperRun(
        base_dir=base_dir,
        latex_template_dir=latex_template_dir,
        template_source_path=osp.join(latex_template_dir, "template.tex"),
        guidelines_source_path=osp.join(latex_template_dir, "guidelines.md"),
        materials_dir=materials_dir,
        user_figures_dir=osp.join(materials_dir, "figures"),
        idea_file_path=osp.join(materials_dir, idea_filename),
        experimental_log_file_path=osp.join(materials_dir, experimental_log_filename),
        latex_writeup_dir=latex_writeup_dir,
        latex_template_path=osp.join(latex_writeup_dir, "template.tex"),
        guidelines_path=osp.join(latex_writeup_dir, "guidelines.md"),
        figures_dir=figures_dir,
        figures_info_path=osp.join(figures_dir, "info.json"),
        outline_v0_path=osp.join(base_dir, "outline_v0.json"),
        outline_file_path=osp.join(base_dir, "outline.json"),
        literature_agent_output_dir=literature_agent_output_dir,
        outline_v1_path=osp.join(literature_agent_output_dir, "outline_v1.json"),
        citation_map_path=osp.join(literature_agent_output_dir, "citation_map.json"),
        plotting_agent_output_dir=plotting_agent_output_dir,
        plotting_results_path=osp.join(
            plotting_agent_output_dir, "plotting_results.json"
        ),
        raw_draft_tex_path=osp.join(latex_writeup_dir, "raw_draft_paper.tex"),
        content_refinement_workdir=content_refinement_workdir,
        refined_pdf_path=osp.join(
            content_refinement_workdir, "final_refined_paper.pdf"
        ),
        final_pdf_path=osp.join(base_dir, "final_paper.pdf"),
        writer_model_name=writer_model_name,
        reflection_model_name=reflection_model_name,
        research_cutoff=research_cutoff,
        use_plotting=use_plotting,
        plotting_model_name=plotting_model_name,
        image_model_name=image_model_name,
        plotting_max_critic_rounds=plotting_max_critic_rounds,
    )

    report = RunReport(run.base_dir)
    journal = StageJournal(run.base_dir, resume=resume)
    if not resume and osp.exists(run.latex_writeup_dir):
        shutil.rmtree(run.latex_writeup_dir)
    if osp.exists(run.final_pdf_path):
        os.remove(run.final_pdf_path)

    error = None
    max_n_tries = 3
    for cur_try in range(max_n_tries):
        try:
            assert osp.exists(
                run.materials_dir
            ), f"Please make sure '{run.materials_dir}' exists!"

            _rebuild_latex_writeup(run)

            assert osp.exists(
                run.guidelines_path
            ), f"No guidelines file detected at '{run.guidelines_path}'!"
            assert osp.exists(
                run.latex_template_path
            ), f"No template file detected at '{run.latex_template_path}'!"
            assert osp.exists(
                run.idea_file_path
            ), f"No idea file detected at '{run.idea_file_path}'!"
            assert osp.exists(
                run.experimental_log_file_path
            ), f"No experimental log file detected at '{run.experimental_log_file_path}'!"
            stages = _stages(run)

            started = time.time()
            if _run_stage(
                report, journal, stages["outline"], lambda: _run_outline(run)
            ):
                time_log["OutlineAgent"] = time.time() - started
            else:
                try:
                    _check_outline(run.outline_v0_path)
                except ValueError:
                    os.remove(run.outline_v0_path)
                    raise

            if run.use_plotting:

                def run_literature_agent():
                    print("[DEBUG] Starting run_literature_agent")
                    ran = _run_stage(
                        report,
                        journal,
                        stages["literature"],
                        lambda: _run_literature(run),
                    )
                    print("[DEBUG] Finished run_literature_agent")
                    return ran

                def run_plotting_agent():
                    print("[DEBUG] Starting run_plotting_agent")
                    ran = _run_stage(
                        report, journal, stages["plotting"], lambda: _run_plotting(run)
                    )
                    print("[DEBUG] Finished run_plotting_agent")
                    return ran

                started = time.time()
                with ThreadPoolExecutor(max_workers=2) as executor:
                    future_lit = executor.submit(run_literature_agent)
                    future_plot = executor.submit(run_plotting_agent)
                failures = [
                    failure
                    for failure in (future_lit.exception(), future_plot.exception())
                    if failure is not None
                ]
                if failures:
                    config_errors = [
                        f for f in failures if isinstance(f, llm.ConfigError)
                    ]
                    terminal = [f for f in failures if _is_terminal(f)]
                    raise (config_errors or terminal or failures)[0]
                literature_ran = future_lit.result()
                plotting_ran = future_plot.result()
                if literature_ran or plotting_ran:
                    time_log["Parallel_Lit_and_Plot"] = time.time() - started

                _publish_figures(run)
            else:
                _run_stage(
                    report, journal, stages["literature"], lambda: _run_literature(run)
                )
            _publish_literature(run)

            started = time.time()
            if _run_stage(
                report, journal, stages["sections"], lambda: _run_sections(run)
            ):
                time_log["SectionWritingAgent"] = time.time() - started

            started = time.time()
            if _run_stage(
                report, journal, stages["refinement"], lambda: _run_refinement(run)
            ):
                time_log["ContentRefinementAgent"] = time.time() - started
            time_log["Total_Time_Span"] = time.time() - time_log["Start_Time_Absolute"]

            if run.use_plotting:
                with open(osp.join(run.base_dir, "time_breakdown.json"), "w") as f:
                    json.dump(time_log, f, indent=4)

            print(
                f" >> Copying final PDF from  {run.refined_pdf_path} to {run.final_pdf_path}...\n"
            )
            shutil.copy(run.refined_pdf_path, run.final_pdf_path)
            print(" >> Final PDF saved to:\n", run.final_pdf_path)
            error = None
            break

        except llm.ConfigError as config_error:
            report.finish(False, cur_try + 1, config_error)
            raise
        except Exception as stage_error:
            error = stage_error
            print(f"[Try {cur_try+1}/{max_n_tries}] EXCEPTION in perform_writeup:")
            print(traceback.format_exc())
            if _is_terminal(stage_error):
                break
            if cur_try + 1 < max_n_tries:
                print("Try again now...")
    else:
        print(f"Writeup failed after {max_n_tries}! Stop here.")

    report.finish(error is None, cur_try + 1, error)
    return error is None


def process_paper_task(
    paper,
    output_dir,
    latex_template_dir,
    idea_filename,
    experimental_log_filename,
    writer_model_name,
    research_cutoff,
    *,
    reflection_model_name: str = "gemini-3.1-pro-preview",
    use_plotting: bool = False,
    plotting_model_name: str = "gemini-3.1-pro-preview",
    image_model_name: str = "gemini-3-pro-image-preview",
    plotting_max_critic_rounds: int = 3,
):
    """
    Worker function to process a single paper.
    Returns a dictionary with results to be handled by the main thread.
    """
    try:
        paper_id = paper["paper_id"]
        print(f"Starting processing for paper '{paper_id}'...")

        paper_dest_dir = osp.join(output_dir, paper_id)
        os.makedirs(paper_dest_dir, exist_ok=True)
        final_paper_path = osp.join(paper_dest_dir, "final_paper.pdf")

        result = {
            "paper_id": paper_id,
            "status": "failed",
            "paper_path": "",
        }

        if True:
            shutil.rmtree(paper_dest_dir, ignore_errors=True)
            os.makedirs(paper_dest_dir, exist_ok=True)

            content_dest_dir = osp.join(paper_dest_dir, "raw_materials")
            os.makedirs(content_dest_dir, exist_ok=True)
            print(
                f"Copying content_folder from {paper['content_folder']} to {content_dest_dir}..."
            )
            shutil.copytree(
                src=paper["content_folder"], dst=content_dest_dir, dirs_exist_ok=True
            )
            print(f"Copying original paper to {content_dest_dir}...")
            shutil.copy(
                src=paper["pdf_path"],
                dst=osp.join(content_dest_dir, "original_paper.pdf"),
            )

            success = write_single_paper(
                base_dir=paper_dest_dir,
                latex_template_dir=latex_template_dir,
                idea_filename=idea_filename,
                experimental_log_filename=experimental_log_filename,
                writer_model_name=writer_model_name,
                reflection_model_name=reflection_model_name,
                research_cutoff=research_cutoff,
                use_plotting=use_plotting,
                plotting_model_name=plotting_model_name,
                image_model_name=image_model_name,
                plotting_max_critic_rounds=plotting_max_critic_rounds,
            )

            if success:
                result["status"] = "success"
                result["paper_path"] = final_paper_path
                print(f"Paper {paper_id} successfully written!")
            else:
                print(f"Paper {paper_id} writing failed.")
                return result

        return result

    except Exception as e:
        print(f"CRITICAL ERROR in worker for paper {paper['paper_id']}: {e}")
        print(traceback.format_exc())
        return {"paper_id": paper["paper_id"], "status": "error", "error": str(e)}


def _load_papers_from_config(
    process_root_folder: bool,
    root_input_folder: str,
    paper_info_path: str,
    n_papers: int,
):
    """Loads a list of paper dictionaries from either a root folder or a JSON file."""
    if process_root_folder:
        if not root_input_folder:
            raise ValueError(
                "Please provide root_input_folder if process_root_folder is True."
            )
        all_papers_candidates = []
        all_paper_ids_raw = os.listdir(root_input_folder)
        all_paper_ids = [
            paper_id
            for paper_id in all_paper_ids_raw
            if os.path.isdir(os.path.join(root_input_folder, paper_id))
        ]
        for paper_id in all_paper_ids:
            content_folder = os.path.join(root_input_folder, paper_id, "raw_materials")
            pdf_path = os.path.join(root_input_folder, paper_id, f"{paper_id}.pdf")
            if not os.path.exists(content_folder) or not os.path.exists(pdf_path):
                continue
            paper_entry = {
                "paper_id": paper_id,
                "content_folder": content_folder,
                "pdf_path": pdf_path,
            }
            all_papers_candidates.append(paper_entry)
    else:
        if not paper_info_path:
            raise ValueError(
                "Please provide paper_info_path if process_root_folder is False."
            )
        with open(paper_info_path, "r") as f:
            all_papers_candidates = json.load(f)

    if n_papers < 0:
        n_papers = len(all_papers_candidates)
    else:
        n_papers = min(n_papers, len(all_papers_candidates))

    return all_papers_candidates[:n_papers]


def _load_logs(output_dir: str):
    """Loads existing logs to support resuming a batch job."""
    paper_writing_log_path = osp.join(output_dir, "paper_writing_log.json")
    write_log = {}
    if osp.exists(paper_writing_log_path):
        with open(paper_writing_log_path, "r") as f:
            write_log = json.load(f)
        print(f"Loaded existing writing log with {len(write_log)} entries.")

    return write_log


def _filter_and_prepare_papers(
    all_papers, write_log, process_root_folder, paper_info_path
):
    """Filters out completed papers and resolves paths."""
    papers_to_process = []
    base_info_dir = ""
    if (not process_root_folder) and (paper_info_path != ""):
        base_info_dir = osp.dirname(paper_info_path)

    for paper in all_papers:
        # Check if already successfully processed in log
        if (
            paper["paper_id"] in write_log
            and write_log[paper["paper_id"]].get("status") == "success"
            and osp.exists(write_log[paper["paper_id"]].get("paper_path", ""))
        ):
            continue

        if not osp.isabs(paper["content_folder"]):
            paper["content_folder"] = osp.join(base_info_dir, paper["content_folder"])
        if not osp.isabs(paper["pdf_path"]):
            paper["pdf_path"] = osp.join(base_info_dir, paper["pdf_path"])

        papers_to_process.append(paper)

    return papers_to_process


def run_batch_writeup(
    latex_template_dir: str,
    process_root_folder: bool = True,
    root_input_folder: str = "",
    paper_info_path: str = "",
    output_dir: str = "",
    output_dir_prefix: str = "",
    date_str: str = "",
    idea_filename: str = "idea_sparse.md",
    experimental_log_filename: str = "experimental_log.md",
    writer_model_name: str = "gemini-3.1-pro-preview",
    research_cutoff: str = "2024-11",
    n_papers=-1,
    max_workers=4,
    *,
    reflection_model_name: str = "gemini-3.1-pro-preview",
    use_plotting: bool = False,
    plotting_model_name: str = "gemini-3.1-pro-preview",
    image_model_name: str = "gemini-3-pro-image-preview",
    plotting_max_critic_rounds: int = 3,
):
    if output_dir == "":
        output_dir = create_log_folder(prefix=output_dir_prefix, date_str=date_str)
    else:
        print(f"Resuming from output_dir = {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    all_papers = _load_papers_from_config(
        process_root_folder, root_input_folder, paper_info_path, n_papers
    )
    write_log = _load_logs(output_dir)

    papers_to_process = _filter_and_prepare_papers(
        all_papers, write_log, process_root_folder, paper_info_path
    )

    print(
        f"Starting batch writeup for {len(papers_to_process)} papers (skipped {len(all_papers) - len(papers_to_process)} already done)."
    )
    print(f"Parallel execution with max_workers={max_workers}")

    paper_writing_log_path = osp.join(output_dir, "paper_writing_log.json")
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                process_paper_task,
                paper=paper,
                output_dir=output_dir,
                latex_template_dir=latex_template_dir,
                idea_filename=idea_filename,
                experimental_log_filename=experimental_log_filename,
                writer_model_name=writer_model_name,
                research_cutoff=research_cutoff,
                reflection_model_name=reflection_model_name,
                use_plotting=use_plotting,
                plotting_model_name=plotting_model_name,
                image_model_name=image_model_name,
                plotting_max_critic_rounds=plotting_max_critic_rounds,
            ): paper["paper_id"]
            for paper in papers_to_process
        }

        for future in tqdm.tqdm(
            as_completed(futures), total=len(futures), desc="Writing Papers"
        ):
            paper_id = futures[future]
            try:
                result = future.result()

                write_log[paper_id] = {
                    "status": result["status"],
                    "paper_path": result.get("paper_path", ""),
                }

                with open(paper_writing_log_path, "w") as f:
                    json.dump(write_log, f, indent=4)

            except Exception as e:
                print(f"Exception handling result for paper {paper_id}: {e}")

    success_count = sum(
        1 for entry in write_log.values() if entry.get("status") == "success"
    )
    error_count = sum(
        1 for entry in write_log.values() if entry.get("status") in ["failed", "error"]
    )

    print("\n" + "=" * 50)
    print("BATCH PROCESSING COMPLETE")
    print(f"Total Papers: {len(all_papers)}")
    print(f"Successfully written: {success_count}")
    print(f"Failed/Error: {error_count}")
    print(f"Logs saved to: {output_dir}")
    print("=" * 50 + "\n")

    return paper_writing_log_path
