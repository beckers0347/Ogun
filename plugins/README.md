# Ogun plugins

A plugin is a folder under `plugins/` with a manifest and a Python file:

```
plugins/
  word_count/
    plugin.json
    plugin.py
```

Ogun reads every `plugin.json` at startup. It imports `plugin.py` only when one of
the plugin's tools is first listed or called, so unused plugins cost nothing.

## plugin.json

```json
{
  "name": "word_count",
  "version": "1.0.0",
  "description": "Count words and lines in project files",
  "entry": "plugin.py",
  "enabled": true,
  "settings": {}
}
```

| Field | Required | Notes |
|---|---|---|
| `name` | no (defaults to the folder name) | lowercase letters, digits and `_`, starting with a letter |
| `version` | no | free text |
| `description` | no | shown in tool listings |
| `entry` | no (default `plugin.py`) | must be a file inside the plugin folder |
| `enabled` | no (default `true`) | `false` keeps the plugin installed but unused |
| `settings` | no | passed to tools as `ctx.settings` |

## Tools: `@ogun_tool`

```python
from ogun.core.plugins import PluginBase, ToolContext, ogun_tool


@ogun_tool(description="Count words in a project file")
def count_words(ctx: ToolContext, path: str) -> dict:
    text = ctx.read(path)          # confined to the project folder
    return {"words": len(text.split()), "lines": text.count("\n") + 1}


class Formatter(PluginBase):       # optional: a class with setup/teardown
    def setup(self, ctx: ToolContext) -> None:
        self.width = ctx.settings.get("width", 80)

    @ogun_tool(
        name="wrap",
        description="Hard-wrap text",
        input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        output_schema={"type": "string"},
    )
    def wrap(self, text: str) -> str:
        import textwrap
        return textwrap.fill(text, self.width)
```

- `name` defaults to the function name, `description` to the first docstring line.
- `input_schema` (JSON Schema) defaults to one built from the signature: every
  parameter except `self`/`ctx` is a property; parameters without defaults are required.
- Declare a `ctx` parameter to receive a `ToolContext`: `ctx.workspace`, `ctx.read()`,
  `ctx.write()` (paths cannot leave the project folder), `ctx.plugin_dir`, `ctx.settings`.
- Arguments are checked against `input_schema` before the call, and return values
  against `output_schema` when given. Exceptions are caught and returned as a
  `ToolResult(ok=False, error=...)`; they never crash Ogun.
- Qualified tool names are `plugin__<plugin>__<tool>`.

Plugins run in the Ogun process with your user's permissions. Only install plugins you trust.
