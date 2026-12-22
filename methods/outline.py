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

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class PlannedFigure(BaseModel):
    figure_id: str
    title: str
    plot_type: Literal["plot", "diagram"]
    data_source: Literal["idea.md", "experimental_log.md", "both"]
    objective: str
    aspect_ratio: Literal[
        "1:1",
        "1:4",
        "2:3",
        "3:2",
        "3:4",
        "4:1",
        "4:3",
        "4:5",
        "5:4",
        "9:16",
        "16:9",
        "21:9",
    ]

    @property
    def image_name(self) -> str:
        return self.figure_id.replace(" ", "_").lower()

    @field_validator("figure_id")
    @classmethod
    def _names_the_figure(cls, figure_id: str) -> str:
        if not figure_id.strip():
            raise ValueError("figure_id is blank")
        return figure_id


class IntroductionStrategy(BaseModel):
    hook_hypothesis: str
    problem_gap_hypothesis: str
    search_directions: list[str]


class RelatedWorkSubsection(BaseModel):
    subsection_title: str
    methodology_cluster: str
    sota_investigation_mission: str
    limitation_hypothesis: str
    limitation_search_queries: list[str]
    bridge_to_our_method: str


class RelatedWorkStrategy(BaseModel):
    overview: str
    subsections: list[RelatedWorkSubsection]


class IntroRelatedWorkPlan(BaseModel):
    introduction_strategy: IntroductionStrategy
    related_work_strategy: RelatedWorkStrategy


class SubsectionPlan(BaseModel):
    subsection_title: str
    content_bullets: list[str]
    citation_hints: list[str]


class SectionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section_title: str
    subsections: list[SubsectionPlan] = Field(default_factory=list)
    content_bullets: list[str] = Field(default_factory=list, exclude=True)
    citation_hints: list[str] = Field(default_factory=list, exclude=True)

    @model_validator(mode="after")
    def _plan_an_undivided_section(self) -> "SectionPlan":
        if not (self.content_bullets or self.citation_hints):
            return self
        if self.subsections:
            raise ValueError("a section with subsections keeps its plan in them")
        undivided = SubsectionPlan(
            subsection_title=self.section_title,
            content_bullets=self.content_bullets,
            citation_hints=self.citation_hints,
        )
        self.subsections, self.content_bullets, self.citation_hints = (
            [undivided],
            [],
            [],
        )
        return self


class Outline(BaseModel):
    plotting_plan: list[PlannedFigure]
    intro_related_work_plan: IntroRelatedWorkPlan
    section_plan: list[SectionPlan]

    @model_validator(mode="after")
    def _plans_work_the_pipeline_can_do(self) -> "Outline":
        files = [figure.image_name for figure in self.plotting_plan]
        shared = sorted({name for name in files if files.count(name) > 1})
        if shared:
            raise ValueError(
                f"figure ids name the same image file: {', '.join(shared)}"
            )
        if not collect_search_tasks(self.model_dump()):
            raise ValueError("the outline plans no literature search")
        return self


def collect_search_tasks(outline: dict) -> list[dict]:
    tasks = []
    plan = outline.get("intro_related_work_plan", {})

    intro_strat = plan.get("introduction_strategy", {})
    for direction in intro_strat.get("search_directions", []):
        tasks.append(
            {
                "section": "Introduction",
                "focus": direction,
                "context": f"Hook: {intro_strat.get('hook_hypothesis', '')}. Gap: {intro_strat.get('problem_gap_hypothesis', '')}",
                "search_type": "exploration",
            }
        )

    rw_strat = plan.get("related_work_strategy", {})
    for sub in rw_strat.get("subsections", []):
        queries = [q for q in sub.get("limitation_search_queries", []) if q.strip()]
        if not queries:
            queries = [
                f"{sub.get('subsection_title', '')} {sub.get('methodology_cluster', '')}"
            ]

        for q in queries:
            tasks.append(
                {
                    "section": f"Related Work: {sub.get('subsection_title', 'General')}",
                    "focus": q,
                    "context": f"Mission: {sub.get('sota_investigation_mission', '')}. Hypothesis: {sub.get('limitation_hypothesis', '')}",
                    "search_type": "exploration",
                }
            )

    blueprint = outline.get("section_plan", [])
    for section in blueprint:
        section_title = section.get("section_title", "Unknown Section")
        for subsection in section.get("subsections", []):
            sub_title = subsection.get("subsection_title", "General")
            bullets = subsection.get("content_bullets", [])
            context_str = " ".join(bullets)

            hints = subsection.get("citation_hints", [])
            for hint in hints:
                tasks.append(
                    {
                        "section": f"{section_title} - {sub_title}",
                        "focus": hint,
                        "context": f"Must-have citation for section covering: {context_str}",
                        "search_type": "targeted",
                    }
                )

    return [task for task in tasks if task["focus"].strip()]
