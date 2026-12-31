"""Environment a handler adds for its own CLI inside the sandbox."""

from odev.plugins.odev_plugin_ai.common.handlers.base import BaseAgentHandler
from odev.plugins.odev_plugin_ai.common.handlers.claude import ClaudeHandler


def test_claude_loads_the_claude_md_of_added_directories() -> None:
    assert ClaudeHandler.agent_env["CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD"] == "1"


def test_claude_can_keep_a_list_of_tasks() -> None:
    assert ClaudeHandler.agent_env["CLAUDE_CODE_ENABLE_TODO_TOOLS"] == "1"


def test_handlers_add_nothing_by_default() -> None:
    assert BaseAgentHandler.agent_env == {}
