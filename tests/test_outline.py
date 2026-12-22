import copy

import pytest
from conftest import PLANNED_FIGURE, VALID_OUTLINE

from methods.outline import Outline, collect_search_tasks
from methods.prompts.outline_agent import outline_agent_system_prompt
from utils import llm

INTRO = ("intro_related_work_plan", "introduction_strategy")
RELATED = ("intro_related_work_plan", "related_work_strategy")
FIRST_SUBSECTION = ("section_plan", 0, "subsections", 0)
REMOVED = object()
UNDIVIDED_SECTION = {
    "section_title": "5. Conclusion",
    "content_bullets": ["Restate the accuracy gain."],
    "citation_hints": ["the paper that introduced LoRA"],
}


def edited(*edits):
    outline = copy.deepcopy(VALID_OUTLINE)
    for path, value in edits:
        *parents, key = path
        target = outline
        for parent in parents:
            target = target[parent]
        if value is REMOVED:
            del target[key]
        else:
            target[key] = value
    return outline


def test_the_outline_prompt_example_is_a_valid_outline():
    example = llm.parse_json(outline_agent_system_prompt.format(cutoff_date="2024-10"))
    Outline.model_validate(example)


@pytest.mark.parametrize(
    "outline",
    [
        VALID_OUTLINE,
        edited((("section_plan", 0, "subsections"), REMOVED)),
        edited(
            ((*INTRO, "search_directions"), []),
            ((*RELATED, "subsections"), []),
        ),
        edited(
            ((*INTRO, "search_directions"), []),
            ((*RELATED, "subsections", 0, "limitation_search_queries"), []),
            ((*FIRST_SUBSECTION, "citation_hints"), []),
        ),
        edited(
            (("plotting_plan",), [PLANNED_FIGURE, {**PLANNED_FIGURE, "figure_id": "b"}])
        ),
        edited((("section_plan",), [UNDIVIDED_SECTION])),
    ],
    ids=[
        "complete",
        "section_without_subsections",
        "only_a_citation_hint",
        "only_a_related_work_cluster",
        "two_figures",
        "undivided_section",
    ],
)
def test_an_outline_the_pipeline_can_use_is_valid(outline):
    Outline.model_validate(outline)


@pytest.mark.parametrize(
    "outline",
    [
        {},
        edited((("section_plan",), REMOVED)),
        {
            **edited((("intro_related_work_plan",), REMOVED)),
            "intro_related_work": VALID_OUTLINE["intro_related_work_plan"],
        },
        edited(((*INTRO, "search_directions"), REMOVED)),
        edited(((*FIRST_SUBSECTION, "content_bullets"), [1])),
        edited((("plotting_plan",), [{**PLANNED_FIGURE, "plot_type": "bar chart"}])),
        edited(
            ((*INTRO, "search_directions"), []),
            ((*RELATED, "subsections"), []),
            ((*FIRST_SUBSECTION, "citation_hints"), []),
        ),
        edited(
            ((*INTRO, "search_directions"), ["  "]),
            ((*RELATED, "subsections"), []),
            ((*FIRST_SUBSECTION, "citation_hints"), [""]),
        ),
        edited(
            (
                ("plotting_plan",),
                [
                    {
                        key: PLANNED_FIGURE[key]
                        for key in PLANNED_FIGURE.keys() - {"figure_id"}
                    }
                ],
            )
        ),
        edited((("plotting_plan",), [{**PLANNED_FIGURE, "figure_id": " "}])),
        edited(
            (
                ("section_plan", 0, "subsection"),
                VALID_OUTLINE["section_plan"][0]["subsections"],
            ),
            (("section_plan", 0, "subsections"), REMOVED),
        ),
        edited(
            (("section_plan", 0, "citation_hints"), ["the paper that introduced LoRA"])
        ),
        edited(
            (
                ("plotting_plan",),
                [
                    {**PLANNED_FIGURE, "figure_id": "Fig A"},
                    {**PLANNED_FIGURE, "figure_id": "fig_a"},
                ],
            )
        ),
    ],
    ids=[
        "empty",
        "no_section_plan",
        "mis_keyed_plan",
        "no_search_directions",
        "bullet_not_text",
        "unknown_plot_type",
        "no_search_task",
        "only_blank_search_entries",
        "figure_without_id",
        "blank_figure_id",
        "mis_keyed_subsections",
        "divided_section_with_its_own_hints",
        "figure_ids_naming_one_file",
    ],
)
def test_an_outline_the_pipeline_cannot_use_is_rejected(outline):
    with pytest.raises(ValueError):
        Outline.model_validate(outline)


def test_keys_the_prompt_does_not_ask_for_are_dropped():
    outline = Outline.model_validate({**VALID_OUTLINE, "notes": "draft"})
    assert outline.model_dump() == VALID_OUTLINE


def test_blank_search_entries_plan_no_search():
    outline = edited(
        ((*INTRO, "search_directions"), [" ", "parameter-efficient fine-tuning"]),
        ((*RELATED, "subsections", 0, "limitation_search_queries"), [""]),
        ((*FIRST_SUBSECTION, "citation_hints"), ["\t"]),
    )
    assert [task["focus"] for task in collect_search_tasks(outline)] == [
        "parameter-efficient fine-tuning",
        "2.1 Adapters Adapter tuning",
    ]


def test_an_undivided_section_keeps_its_plan_as_one_subsection():
    outline = Outline.model_validate(
        edited((("section_plan",), [UNDIVIDED_SECTION]))
    ).model_dump()

    assert outline["section_plan"] == [
        {
            "section_title": "5. Conclusion",
            "subsections": [
                {
                    "subsection_title": "5. Conclusion",
                    "content_bullets": ["Restate the accuracy gain."],
                    "citation_hints": ["the paper that introduced LoRA"],
                }
            ],
        }
    ]
    assert Outline.model_validate(outline).model_dump() == outline


def test_the_prompt_example_with_a_flat_abstract_plans_the_same_searches():
    example = llm.parse_json(outline_agent_system_prompt.format(cutoff_date="2024-10"))
    abstract = example["section_plan"][0]
    flat = {
        "section_title": abstract["section_title"],
        "content_bullets": abstract["subsections"][0]["content_bullets"],
        "citation_hints": abstract["subsections"][0]["citation_hints"],
    }
    flattened = {**example, "section_plan": [flat, *example["section_plan"][1:]]}

    tasks = collect_search_tasks(Outline.model_validate(flattened).model_dump())

    assert len(tasks) == len(collect_search_tasks(example)) == 15
