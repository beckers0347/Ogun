"""Example plugin: see plugins/README.md."""

from ogun.core.plugins import ToolContext, ogun_tool


@ogun_tool(description="Count words and lines in a project file")
def count_words(ctx: ToolContext, path: str) -> dict:
    text = ctx.read(path)
    return {"path": path, "words": len(text.split()), "lines": len(text.splitlines())}
