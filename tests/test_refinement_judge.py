from methods.prompts.content_refinement_agent import (
    content_refinement_agent_system_prompt,
)


def test_the_refinement_prompt_does_not_ask_to_hide_limitations():
    assert "Never explicitly state a limitation" not in (
        content_refinement_agent_system_prompt
    )
