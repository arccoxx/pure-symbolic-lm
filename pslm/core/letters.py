"""Graphemes. Each character of the normalized input is a trace step."""

from __future__ import annotations

from pslm.core.trace import step


def graphemes(text: str) -> list[dict]:
    traces = []
    for index, char in enumerate(text):
        kind = "space" if char == " " else "mark" if not char.isalpha() else "letter"
        traces.append(step("letter", f"letter:{index}", f"{kind}:{char}"))
    return traces
