import json

import pytest

from methods.agents import plotting_agent
from methods.agents.plotting_agent import PlottingAgent, process_single_figure
from utils import llm
from utils.plot_sandbox import RenderResult

pytestmark = pytest.mark.usefixtures("hermetic")
MODEL_STEPS = (
    "retrieve_few_shot_examples",
    "predict_figure_content",
    "style_figure_content",
    "generate_figure_visuals",
    "critique_and_revise_figure",
    "generate_figure_caption",
)


@pytest.fixture
def model_steps(monkeypatch):
    called = []

    def step(name):
        def run(**kwargs):
            called.append((name, kwargs["task_name"]))
            return {
                "critique_and_revise_figure": ("Final.", "No changes needed."),
                "generate_figure_visuals": RenderResult(base64_image="aW1hZ2U="),
            }.get(name, f"{name} output")

        return run

    for name in MODEL_STEPS:
        monkeypatch.setattr(plotting_agent, name, step(name))
    return called


@pytest.mark.parametrize("image_model", ["copilot:gpt-5", "openai:gpt-image-1"])
def test_a_diagram_fails_before_any_model_call_without_image_generation(
    tmp_path, model_steps, image_model
):
    plan = {"figure_id": "Figure 1", "plot_type": "diagram"}
    with pytest.raises(llm.CapabilityError, match="image generation") as raised:
        process_single_figure(plan, str(tmp_path), image_model_name=image_model)
    assert raised.value.capability is llm.Capability.IMAGE_OUTPUT
    assert model_steps == []


def test_plots_still_come_out_when_the_image_model_cannot_draw_diagrams(
    tmp_path, model_steps
):
    outline = tmp_path / "outline.json"
    outline.write_text(
        json.dumps(
            {
                "plotting_plan": [
                    {"figure_id": "Figure 1", "plot_type": "plot"},
                    {"figure_id": "Figure 2", "plot_type": "diagram"},
                ]
            }
        )
    )
    agent = PlottingAgent(image_model_name="copilot:gpt-5")
    results = agent.run(str(outline), str(tmp_path))
    assert [result["figure_id"] for result in results] == ["Figure 1"]
    assert {task for _, task in model_steps} == {"plot"}


def test_the_default_gemini_image_model_passes_without_credentials(
    tmp_path, model_steps
):
    plan = {"figure_id": "Figure 1", "plot_type": "diagram"}
    assert process_single_figure(plan, str(tmp_path))["task_name"] == "diagram"
