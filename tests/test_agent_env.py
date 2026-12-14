"""Environment a handler adds for its own CLI inside the sandbox."""

from odev.plugins.odev_plugin_ai.common.handlers.base import BaseAgentHandler
from odev.plugins.odev_plugin_ai.common.handlers.claude import ClaudeHandler


def test_claude_loads_the_claude_md_of_added_directories() -> None:
    assert ClaudeHandler.agent_env["CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD"] == "1"


def test_handlers_add_nothing_by_default() -> None:
    assert BaseAgentHandler.agent_env == {}


def test_the_users_secrets_stay_out_of_the_sandbox() -> None:
    """Exported keys and passwords never reach the agent (audit H11)."""
    from odev.plugins.odev_plugin_ai.common.agent import inherited_env  # noqa: PLC0415

    kept = inherited_env(
        {
            "TERM": "xterm-256color",
            "LC_ALL": "fr_BE.UTF-8",
            "ANTHROPIC_API_KEY": "the agent's own",
            "AWS_SECRET_ACCESS_KEY": "x",
            "PGPASSWORD": "x",
            "SSH_AUTH_SOCK": "/run/user/1000/ssh",
            "GITHUB_TOKEN": "x",
        }
    )
    assert kept == {"TERM": "xterm-256color", "LC_ALL": "fr_BE.UTF-8", "ANTHROPIC_API_KEY": "the agent's own"}


def test_bwrap_starts_from_an_empty_environment() -> None:
    import inspect  # noqa: PLC0415

    from odev.plugins.odev_plugin_ai.common.sandbox import bwrap  # noqa: PLC0415

    assert 'head, redirects = "bwrap --clearenv"' in inspect.getsource(bwrap.BwrapSandbox.execute)
