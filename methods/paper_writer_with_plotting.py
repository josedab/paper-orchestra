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

from methods import paper_writer


def write_single_paper(
    base_dir,
    latex_template_dir,
    idea_filename="idea_dense.md",
    experimental_log_filename="experimental_log.md",
    writer_model_name: str = "gemini-3.1-pro-preview",
    reflection_model_name: str = "gemini-3.1-pro-preview",
    plotting_model_name: str = "gemini-3.1-pro-preview",
    image_model_name: str = "gemini-3-pro-image-preview",
    research_cutoff: str = "2024-11",
    plotting_max_critic_rounds: int = 3,
    reviewer_model_name: str = "gemini-3-flash-preview",
):
    return paper_writer.write_single_paper(
        base_dir=base_dir,
        latex_template_dir=latex_template_dir,
        idea_filename=idea_filename,
        experimental_log_filename=experimental_log_filename,
        writer_model_name=writer_model_name,
        reflection_model_name=reflection_model_name,
        research_cutoff=research_cutoff,
        use_plotting=True,
        plotting_model_name=plotting_model_name,
        image_model_name=image_model_name,
        plotting_max_critic_rounds=plotting_max_critic_rounds,
        reviewer_model_name=reviewer_model_name,
    )


def process_paper_task(
    paper,
    output_dir,
    latex_template_dir,
    idea_filename,
    experimental_log_filename,
    writer_model_name,
    plotting_model_name,
    image_model_name,
    plotting_max_critic_rounds,
    research_cutoff,
    reviewer_model_name="gemini-3-flash-preview",
):
    return paper_writer.process_paper_task(
        paper=paper,
        output_dir=output_dir,
        latex_template_dir=latex_template_dir,
        idea_filename=idea_filename,
        experimental_log_filename=experimental_log_filename,
        writer_model_name=writer_model_name,
        research_cutoff=research_cutoff,
        use_plotting=True,
        plotting_model_name=plotting_model_name,
        image_model_name=image_model_name,
        plotting_max_critic_rounds=plotting_max_critic_rounds,
        reviewer_model_name=reviewer_model_name,
    )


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
    plotting_model_name: str = "gemini-3.1-pro-preview",
    image_model_name: str = "gemini-3-pro-image-preview",
    plotting_max_critic_rounds: int = 3,
    research_cutoff: str = "2024-11",
    n_papers=-1,
    max_workers=4,
    reviewer_model_name: str = "gemini-3-flash-preview",
):
    return paper_writer.run_batch_writeup(
        latex_template_dir=latex_template_dir,
        process_root_folder=process_root_folder,
        root_input_folder=root_input_folder,
        paper_info_path=paper_info_path,
        output_dir=output_dir,
        output_dir_prefix=output_dir_prefix,
        date_str=date_str,
        idea_filename=idea_filename,
        experimental_log_filename=experimental_log_filename,
        writer_model_name=writer_model_name,
        research_cutoff=research_cutoff,
        n_papers=n_papers,
        max_workers=max_workers,
        use_plotting=True,
        plotting_model_name=plotting_model_name,
        image_model_name=image_model_name,
        plotting_max_critic_rounds=plotting_max_critic_rounds,
        reviewer_model_name=reviewer_model_name,
    )
