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
import json
import base64
import concurrent.futures

from methods.run_report import StageOutcome, describe
from utils.common_utils import load_md_file
from utils import llm
from utils.paper_banana_utils import (
    retrieve_few_shot_examples,
    predict_figure_content,
    style_figure_content,
    generate_figure_visuals,
    critique_and_revise_figure,
    generate_figure_caption,
)


def print_render_failure(figure_id, render):
    if render.error:
        lines = ["Render failed:", *render.error.splitlines()]
        print("\n".join(f"[{figure_id}] {line}" for line in lines))


def process_single_figure(
    fig_plan,
    raw_materials_dir,
    model_name="gemini-3.1-pro-preview",
    image_model_name="gemini-3-pro-image-preview",
    max_critic_rounds=3,
):
    print(f"Processing figure: {fig_plan.get('figure_id', 'Unknown')}")
    title = fig_plan.get("title", "")
    plot_type = fig_plan.get("plot_type", "").lower()
    data_source_str = fig_plan.get("data_source", "").lower()
    objective = fig_plan.get("objective", "")
    aspect_ratio = fig_plan.get("aspect_ratio", "16:9")

    if plot_type not in ["plot", "diagram"]:
        task_name = "plot" if "chart" in plot_type or "plot" in plot_type else "diagram"
    else:
        task_name = plot_type
    if task_name == "diagram":
        llm.require(image_model_name, llm.Capability.IMAGE_OUTPUT)

    # Gather raw material
    raw_content = ""
    for filename in os.listdir(raw_materials_dir):
        if not filename.endswith(".md"):
            continue

        match = False
        filename_lower = filename.lower()
        if "idea" in data_source_str and "idea" in filename_lower:
            match = True
        if "experiment" in data_source_str and "experiment" in filename_lower:
            match = True

        if match or filename_lower in data_source_str:
            filepath = os.path.join(raw_materials_dir, filename)
            raw_content += f"\n--- {filename} ---\n"
            raw_content += load_md_file(filepath)

    if not raw_content:
        for filename in ["experimental_log.md", "idea_sparse.md"]:
            filepath = os.path.join(raw_materials_dir, filename)
            if os.path.exists(filepath):
                raw_content += f"\n--- {filename} ---\n"
                raw_content += load_md_file(filepath)

    # 1. Retrieve few-shot examples
    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Retrieving few-shot examples...")
    visual_intent = f"Title: {title}\nObjective: {objective}"
    examples = retrieve_few_shot_examples(
        task_name=task_name,
        raw_content=raw_content,
        description=visual_intent,
        model_name=model_name,
    )

    # 2. Plan/Predict Content
    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Planning figure content...")
    figure_desc = predict_figure_content(
        task_name=task_name,
        raw_content=raw_content,
        description=visual_intent,
        examples=examples,
        model_name=model_name,
    )

    # 3. Stylist Refinement
    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Styling figure content...")
    styled_figure_desc = style_figure_content(
        task_name=task_name,
        raw_content=raw_content,
        description=visual_intent,
        figure_desc=figure_desc,
        model_name=model_name,
    )

    # 4. Initial Generation
    print(
        f"[{fig_plan.get('figure_id', 'Unknown')}] Generating initial visual with aspect ratio {aspect_ratio}..."
    )
    render = generate_figure_visuals(
        task_name=task_name,
        figure_description=styled_figure_desc,
        model_name=model_name,
        image_model_name=image_model_name,
        aspect_ratio=aspect_ratio,
    )
    print_render_failure(fig_plan.get("figure_id", "Unknown"), render)

    current_description = styled_figure_desc

    # 5. Critic Iteration
    critic_history = []
    for round_idx in range(max_critic_rounds):
        print(
            f"[{fig_plan.get('figure_id', 'Unknown')}] Running critic round {round_idx + 1}/{max_critic_rounds}..."
        )
        try:
            revised_desc, suggestions = critique_and_revise_figure(
                task_name=task_name,
                raw_content=raw_content,
                description=visual_intent,
                figure_desc=current_description,
                render=render,
                round_idx=round_idx,
                model_name=model_name,
            )

            critic_history.append(
                {
                    "round": round_idx,
                    "suggestions": suggestions,
                    "revised_description": revised_desc,
                }
            )

            if suggestions.strip() == "No changes needed.":
                print(
                    f"[{fig_plan.get('figure_id', 'Unknown')}] Critic round {round_idx + 1}: No changes needed. Finishing refinement."
                )
                break

            print(
                f"[{fig_plan.get('figure_id', 'Unknown')}] Critic round {round_idx + 1}: Changes needed. Re-generating based on suggestions..."
            )
            render = generate_figure_visuals(
                task_name=task_name,
                figure_description=revised_desc,
                model_name=model_name,
                image_model_name=image_model_name,
                aspect_ratio=aspect_ratio,
            )
            current_description = revised_desc
            print_render_failure(fig_plan.get("figure_id", "Unknown"), render)
        except llm.ConfigError:
            raise
        except Exception as e:
            print(
                f"[ERROR in {fig_plan.get('figure_id', 'Unknown')} Critic Round {round_idx + 1}]: {e}"
            )
            critic_history.append({"round": round_idx, "failed": describe(e)})
            break

    caption = ""
    caption_error = None
    if render.base64_image:
        print(f"[{fig_plan.get('figure_id', 'Unknown')}] Generating caption...")
        try:
            caption = generate_figure_caption(
                task_name=task_name,
                raw_content=raw_content,
                description=visual_intent,
                figure_desc=current_description,
                base64_image=render.base64_image,
                model_name=model_name,
            )
        except llm.ConfigError:
            raise
        except Exception as e:
            print(f"[ERROR in {fig_plan.get('figure_id', 'Unknown')} Caption]: {e}")
            caption_error = describe(e)

    clean_description = current_description
    if "Detailed Description:" in clean_description:
        clean_description = clean_description.replace(
            "Detailed Description:", ""
        ).strip()
    if "**Detailed Description:**" in clean_description:
        clean_description = clean_description.replace(
            "**Detailed Description:**", ""
        ).strip()

    print(f"[{fig_plan.get('figure_id', 'Unknown')}] Figure processing complete.")
    return {
        "figure_id": fig_plan.get("figure_id"),
        "title": title,
        "task_name": task_name,
        "description": clean_description,
        "caption": caption,
        "aspect_ratio": aspect_ratio,
        "critic_history": critic_history,
        "base64_img": None if caption_error else render.base64_image,
        "render_error": render.error,
        "caption_error": caption_error,
    }


class PlottingAgent:
    def __init__(
        self,
        model_name: str = "gemini-3.1-pro-preview",
        image_model_name: str = "gemini-3-pro-image-preview",
        max_critic_rounds: int = 3,
    ):
        self.model_name = model_name
        self.image_model_name = image_model_name
        self.max_critic_rounds = max_critic_rounds

    def run(
        self,
        outline_json_path: str,
        raw_materials_dir: str,
        output_filepath: str = None,
    ):
        with open(outline_json_path, "r", encoding="utf-8") as f:
            outline_data = json.load(f)

        plotting_plan = outline_data.get("plotting_plan", [])

        results = []
        not_produced = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                executor.submit(
                    process_single_figure,
                    plan,
                    raw_materials_dir,
                    self.model_name,
                    self.image_model_name,
                    self.max_critic_rounds,
                ): plan
                for plan in plotting_plan
            }
            for future in concurrent.futures.as_completed(futures):
                try:
                    res = future.result()
                    results.append(res)
                except Exception as e:
                    cannot_draw = (
                        isinstance(e, llm.CapabilityError)
                        and e.capability is llm.Capability.IMAGE_OUTPUT
                    )
                    if isinstance(e, llm.ConfigError) and not cannot_draw:
                        executor.shutdown(wait=False, cancel_futures=True)
                        raise
                    plan = futures[future]
                    import traceback

                    print(f"[ERROR] Failed processing {plan.get('figure_id')}: {e}")
                    traceback.print_exc()
                    not_produced.append(
                        {"figure_id": plan.get("figure_id"), "reason": describe(e)}
                    )

        unpublished = {}
        if output_filepath:
            output_dir = os.path.dirname(output_filepath)
            os.makedirs(output_dir, exist_ok=True)
            figures_dir = os.path.join(output_dir, "figures")
            os.makedirs(figures_dir, exist_ok=True)

            published = {}
            for index, res in enumerate(results):
                image = res.pop("base64_img", None)
                if not image:
                    continue
                figure_id = res.get("figure_id")
                if not isinstance(figure_id, str) or not figure_id:
                    unpublished[index] = "missing figure id"
                    continue
                fig_id_clean = figure_id.replace(" ", "_").lower()
                if fig_id_clean in published:
                    unpublished[index] = (
                        f"figure id collides with {published[fig_id_clean]}"
                    )
                    continue
                published[fig_id_clean] = figure_id
                img_path = os.path.join(figures_dir, f"{fig_id_clean}.jpg")
                try:
                    with open(img_path, "wb") as fh:
                        fh.write(base64.b64decode(image))
                    print(f"Saved {img_path}")
                    res["image_path"] = f"figures/{fig_id_clean}.jpg"
                except Exception as e:
                    print(f"Failed to save image {fig_id_clean}: {e}")

            with open(output_filepath, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4)

        for index, res in enumerate(results):
            if not res.get("image_path"):
                error = res.get("render_error") or res.get("caption_error") or ""
                error_lines = error.strip().splitlines()
                not_produced.append(
                    {
                        "figure_id": res.get("figure_id"),
                        "reason": unpublished.get(index)
                        or (error_lines[-1] if error_lines else "no image saved"),
                    }
                )
        critic_failures = sum(
            "failed" in entry for res in results for entry in res["critic_history"]
        )
        degraded = []
        if not_produced:
            degraded.append(
                f"figures not produced: {len(not_produced)} of {len(plotting_plan)} planned"
            )
        if critic_failures:
            degraded.append(f"failed critic rounds: {critic_failures}")
        self.outcome = StageOutcome(
            tuple(degraded),
            {
                "figures_planned": len(plotting_plan),
                "figures_produced": sum("image_path" in res for res in results),
                "figures_not_produced": not_produced,
                "critic_failures": critic_failures,
            },
        )
        return results
