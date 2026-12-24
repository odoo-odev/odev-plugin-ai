"""--structured: the prompt odev made reaches the app, which sends it as the first message."""

import io
import json

from odev.plugins.odev_plugin_ai.common.mixins import STRUCTURED_PROMPT_TYPE, write_structured_prompt


def test_the_prompt_is_one_json_line_the_app_reads_first() -> None:
    stream = io.StringIO()
    write_structured_prompt("Analyse the task.\n\nThe task was copied... saved in `/x/task.md`", stream)
    lines = stream.getvalue().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {
        "type": STRUCTURED_PROMPT_TYPE,
        "text": "Analyse the task.\n\nThe task was copied... saved in `/x/task.md`",
    }
