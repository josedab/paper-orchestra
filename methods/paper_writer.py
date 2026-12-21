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
import shutil
import traceback
import json
import time
import tqdm
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from methods.agents.outline_agent import OutlineAgent
from methods.agents.literature_review_agent import HybridLiteratureAgent
from methods.agents.plotting_agent import PlottingAgent
from methods.agents.section_writing_agent import SectionWritingAgent
from methods.agents.content_refinement_agent import ContentRefinementAgent

from utils.common_utils import (
    create_log_folder,
)


@dataclass(frozen=True)
class _PaperRun:
    base_dir: str
    latex_template_dir: str
    materials_dir: str
    idea_file_path: str
    experimental_log_file_path: str
    latex_writeup_dir: str
    latex_template_path: str
    guidelines_path: str
    figures_dir: str
    figures_info_path: str
    outline_file_path: str
    literature_agent_output_dir: str
    citation_map_path: str
    plotting_results_path: str
    raw_draft_tex_path: str
    content_refinement_workdir: str
    final_pdf_path: str
    writer_model_name: str
    reflection_model_name: str
    research_cutoff: str
    use_plotting: bool
    plotting_model_name: str
    image_model_name: str
    plotting_max_critic_rounds: int


def _run_outline(run: _PaperRun):
    OutlineAgent(model_name=run.writer_model_name, cutoff_date=run.research_cutoff).run(
        idea_file=run.idea_file_path,
        experimental_log_file=run.experimental_log_file_path,
        latex_template_file=run.latex_template_path,
        conference_guidelines_file=run.guidelines_path,
        output_filepath=run.outline_file_path,
    )


def _run_literature(run: _PaperRun):
    HybridLiteratureAgent(
        idea_path=run.idea_file_path,
        experimental_log_path=run.experimental_log_file_path,
        latex_template_path=run.latex_template_path,
        conference_guidelines_path=run.guidelines_path,
        output_dir=run.literature_agent_output_dir,
        model_name=run.writer_model_name,
        max_workers=3,
    ).run(
        outline_path=run.outline_file_path,
        cutoff_date=run.research_cutoff,
    )


def _run_plotting(run: _PaperRun):
    return PlottingAgent(
        model_name=run.plotting_model_name,
        image_model_name=run.image_model_name,
        max_critic_rounds=run.plotting_max_critic_rounds,
    ).run(
        outline_json_path=run.outline_file_path,
        raw_materials_dir=run.materials_dir,
        output_filepath=run.plotting_results_path,
    )


def _publish_figures(run: _PaperRun, plot_results):
    figures_info = []
    for plot_obj in plot_results:
        if "image_path" in plot_obj:
            src_plot = osp.join(run.base_dir, plot_obj["image_path"])
            dst_plot = osp.join(run.latex_writeup_dir, plot_obj["image_path"])
            if osp.exists(src_plot):
                os.makedirs(osp.dirname(dst_plot), exist_ok=True)
                shutil.copy(src_plot, dst_plot)
                figures_info.append(
                    {
                        "name": osp.basename(dst_plot),
                        "caption": plot_obj.get("caption", ""),
                    }
                )

    with open(run.figures_info_path, "w") as f:
        json.dump(figures_info, f, indent=4)


def _publish_literature(run: _PaperRun):
    shutil.copy(
        osp.join(run.literature_agent_output_dir, "outline_v1.json"),
        run.outline_file_path,
    )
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
        outline_path=run.outline_file_path,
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

    return ContentRefinementAgent(
        experimental_log_path=run.experimental_log_file_path,
        citation_map_path=run.citation_map_path,
        guidelines_path=run.guidelines_path,
        model_name=run.reflection_model_name,
        max_reflections=3,
        work_dir=run.content_refinement_workdir,
    ).run(texfile_path=run.raw_draft_tex_path)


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
):
    time_log = {"Start_Time_Absolute": time.time()}

    materials_dir = osp.join(base_dir, "raw_materials")
    latex_writeup_dir = osp.join(base_dir, "latex_writeup")
    figures_dir = osp.join(latex_writeup_dir, "figures")
    literature_agent_output_dir = osp.join(base_dir, "literature_agent_output")
    run = _PaperRun(
        base_dir=base_dir,
        latex_template_dir=latex_template_dir,
        materials_dir=materials_dir,
        idea_file_path=osp.join(materials_dir, idea_filename),
        experimental_log_file_path=osp.join(materials_dir, experimental_log_filename),
        latex_writeup_dir=latex_writeup_dir,
        latex_template_path=osp.join(latex_writeup_dir, "template.tex"),
        guidelines_path=osp.join(latex_writeup_dir, "guidelines.md"),
        figures_dir=figures_dir,
        figures_info_path=osp.join(figures_dir, "info.json"),
        outline_file_path=osp.join(base_dir, "outline.json"),
        literature_agent_output_dir=literature_agent_output_dir,
        citation_map_path=osp.join(literature_agent_output_dir, "citation_map.json"),
        plotting_results_path=osp.join(base_dir, "plotting_results.json"),
        raw_draft_tex_path=osp.join(latex_writeup_dir, "raw_draft_paper.tex"),
        content_refinement_workdir=osp.join(base_dir, "content_refinement_workdir"),
        final_pdf_path=osp.join(base_dir, "final_paper.pdf"),
        writer_model_name=writer_model_name,
        reflection_model_name=reflection_model_name,
        research_cutoff=research_cutoff,
        use_plotting=use_plotting,
        plotting_model_name=plotting_model_name,
        image_model_name=image_model_name,
        plotting_max_critic_rounds=plotting_max_critic_rounds,
    )

    if osp.exists(run.latex_writeup_dir):
        shutil.rmtree(run.latex_writeup_dir)
    if osp.exists(run.final_pdf_path):
        os.remove(run.final_pdf_path)

    user_figures_dir = osp.join(run.materials_dir, "figures")
    if run.use_plotting:
        os.makedirs(run.figures_dir, exist_ok=True)
    elif osp.exists(user_figures_dir):
        shutil.copytree(user_figures_dir, run.figures_dir, dirs_exist_ok=True)

    max_n_tries = 3
    for cur_try in range(max_n_tries):
        try:
            assert osp.exists(
                run.materials_dir
            ), f"Please make sure '{run.materials_dir}' exists!"

            shutil.copytree(
                run.latex_template_dir, run.latex_writeup_dir, dirs_exist_ok=True
            )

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

            started = time.time()
            _run_outline(run)
            time_log["OutlineAgent"] = time.time() - started

            if run.use_plotting:

                def run_literature_agent():
                    print("[DEBUG] Starting run_literature_agent")
                    _run_literature(run)
                    print("[DEBUG] Finished run_literature_agent")

                def run_plotting_agent():
                    print("[DEBUG] Starting run_plotting_agent")
                    plot_results = _run_plotting(run)
                    print("[DEBUG] Finished run_plotting_agent")
                    return plot_results

                started = time.time()
                with ThreadPoolExecutor(max_workers=2) as executor:
                    future_lit = executor.submit(run_literature_agent)
                    future_plot = executor.submit(run_plotting_agent)

                    future_lit.result()
                    plot_results = future_plot.result()
                time_log["Parallel_Lit_and_Plot"] = time.time() - started

                _publish_figures(run, plot_results)
            else:
                _run_literature(run)
            _publish_literature(run)

            started = time.time()
            _run_sections(run)
            time_log["SectionWritingAgent"] = time.time() - started

            started = time.time()
            refined_pdf_path = _run_refinement(run)
            time_log["ContentRefinementAgent"] = time.time() - started
            time_log["Total_Time_Span"] = time.time() - time_log["Start_Time_Absolute"]

            if run.use_plotting:
                with open(osp.join(run.base_dir, "time_breakdown.json"), "w") as f:
                    json.dump(time_log, f, indent=4)

            assert osp.exists(
                refined_pdf_path
            ), f"Content Refinement Agent failed to produce final PDF at {refined_pdf_path}!"

            print(
                f" >> Copying final PDF from  {refined_pdf_path} to {run.final_pdf_path}...\n"
            )
            shutil.copy(refined_pdf_path, run.final_pdf_path)
            print(" >> Final PDF saved to:\n", run.final_pdf_path)

            return True

        except Exception:
            print(f"[Try {cur_try+1}/{max_n_tries}] EXCEPTION in perform_writeup:")
            print(traceback.format_exc())
            if cur_try + 1 < max_n_tries:
                print("Try again now...")

    print(f"Writeup failed after {max_n_tries}! Stop here.")
    return False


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
