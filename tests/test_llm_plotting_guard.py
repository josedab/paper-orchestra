import json

import pytest

from methods import paper_writer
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


@pytest.mark.parametrize(
    "error",
    [
        llm.ConfigError("Missing GEMINI_API_KEY."),
        llm.CapabilityError(
            llm.parse_model("copilot:gpt-5"), llm.Capability.IMAGE_INPUT
        ),
    ],
    ids=["config_error", "image_input"],
)
def test_a_config_error_other_than_image_generation_stops_the_stage(
    tmp_path, model_steps, monkeypatch, error
):
    def misconfigured(**kwargs):
        raise error

    monkeypatch.setattr(plotting_agent, "retrieve_few_shot_examples", misconfigured)
    outline = tmp_path / "outline.json"
    outline.write_text(
        json.dumps({"plotting_plan": [{"figure_id": "Figure 1", "plot_type": "plot"}]})
    )

    with pytest.raises(type(error)):
        PlottingAgent().run(str(outline), str(tmp_path))


def test_plotting_reports_figures_planned_against_produced(
    fake_agents, paper_dirs, model_steps, monkeypatch
):
    run_dir, template_dir = paper_dirs

    def critic_is_down(**kwargs):
        raise llm.CallFailed(llm.parse_model("gemini:fake"), 5, False, "503")

    monkeypatch.setattr(paper_writer, "PlottingAgent", PlottingAgent)
    monkeypatch.setattr(plotting_agent, "critique_and_revise_figure", critic_is_down)
    fake_agents.plotting_plan = [
        {"figure_id": "Figure 1", "title": "Accuracy", "plot_type": "plot"},
        {"figure_id": "Figure 2", "title": "Method", "plot_type": "diagram"},
    ]

    assert paper_writer.write_single_paper(
        str(run_dir),
        str(template_dir),
        use_plotting=True,
        image_model_name="copilot:gpt-5",
    )

    report = json.loads((run_dir / "run_report.json").read_text())
    assert report["status"] == "degraded"
    plotting = report["stages"]["plotting"]
    assert plotting["degraded"] == [
        "figures not produced: 1 of 2 planned",
        "failed critic rounds: 1",
    ]
    not_produced = plotting["details"].pop("figures_not_produced")
    assert [
        (figure["figure_id"], figure["reason"].split(":")[0]) for figure in not_produced
    ] == [("Figure 2", "CapabilityError")]
    assert plotting["details"] == {
        "figures_planned": 2,
        "figures_produced": 1,
        "critic_failures": 1,
    }


def plot(tmp_path, plan):
    outline = tmp_path / "outline.json"
    outline.write_text(json.dumps({"plotting_plan": plan}))
    agent = PlottingAgent()
    agent.run(
        str(outline),
        str(tmp_path),
        output_filepath=str(tmp_path / "plots" / "plotting_results.json"),
    )
    return agent.outcome


def test_colliding_figure_ids_publish_one_image(tmp_path, model_steps):
    outcome = plot(
        tmp_path,
        [
            {"figure_id": "fig_LoRA", "plot_type": "plot"},
            {"figure_id": "fig_lora", "plot_type": "plot"},
        ],
    )

    assert (
        outcome.details["figures_planned"],
        outcome.details["figures_produced"],
    ) == (
        2,
        1,
    )
    [lost] = outcome.details["figures_not_produced"]
    kept = ({"fig_LoRA", "fig_lora"} - {lost["figure_id"]}).pop()
    assert lost["reason"] == f"figure id collides with {kept}"
    assert outcome.degraded == ("figures not produced: 1 of 2 planned",)
    assert [path.name for path in (tmp_path / "plots" / "figures").iterdir()] == [
        "fig_lora.jpg"
    ]


def test_a_figure_without_an_id_is_not_produced(tmp_path, model_steps):
    outcome = plot(
        tmp_path,
        [{"plot_type": "plot"}, {"figure_id": "Figure 1", "plot_type": "plot"}],
    )

    assert outcome.details["figures_not_produced"] == [
        {"figure_id": None, "reason": "missing figure id"}
    ]
    assert outcome.details["figures_produced"] == 1


def test_a_caption_failure_keeps_the_figure_record_and_its_critic_rounds(
    tmp_path, model_steps, monkeypatch
):
    def critic_is_down(**kwargs):
        raise llm.CallFailed(llm.parse_model("gemini:fake"), 5, False, "503")

    def captioner_is_down(**kwargs):
        raise RuntimeError("caption model unavailable")

    monkeypatch.setattr(plotting_agent, "critique_and_revise_figure", critic_is_down)
    monkeypatch.setattr(plotting_agent, "generate_figure_caption", captioner_is_down)

    outcome = plot(tmp_path, [{"figure_id": "Figure 1", "plot_type": "plot"}])

    assert outcome.details["critic_failures"] == 1
    assert outcome.details["figures_not_produced"] == [
        {"figure_id": "Figure 1", "reason": "RuntimeError: caption model unavailable"}
    ]
    [record] = json.loads((tmp_path / "plots" / "plotting_results.json").read_text())
    assert record["caption_error"] == "RuntimeError: caption model unavailable"
    assert "image_path" not in record


@pytest.mark.xfail(
    strict=True, reason="a ConfigError leaves the queued figures running"
)
def test_a_config_error_cancels_the_queued_figures(
    tmp_path, model_steps, monkeypatch, misconfigured_calls
):
    monkeypatch.setattr(
        plotting_agent, "retrieve_few_shot_examples", misconfigured_calls.call
    )

    with pytest.raises(llm.ConfigError):
        plot(
            tmp_path,
            [
                {"figure_id": f"Figure {index}", "plot_type": "plot"}
                for index in range(12)
            ],
        )

    assert misconfigured_calls.count <= 5 + 1
