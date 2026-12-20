# Adding tools Rin can use

Rin loads explicitly configured Python functions at startup. Each function
receives a staging `ToolRegistry` and registers one or more `ToolDefinition`s.
A batch is added only after every definition is valid and its names are unique.
A failed plugin leaves built-in tools available and reports its error type at
startup. Duplicate names and the reserved `ask_expert` name are rejected.

This is an extension interface for **trusted local code**, not a Python sandbox.
Install dependencies yourself and review a plugin before configuring it. Rin
cannot install or enable arbitrary plugins through conversation. A plugin runs
in Rin's process; handlers that contact services should use explicit timeouts.

## Minimal example

Create `rin_local_tools.py` in the project folder:

```python
from datetime import datetime

from tools.registry import ToolDefinition, ToolSchema


def register_tools(registry):
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="local_clock",
            description="Read the current local time and UTC offset on Rin's computer.",
            args_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        handler=lambda args, ctx: {"time": datetime.now().astimezone().isoformat()},
        summarize=lambda data: data["time"],
    ))
```

Configure your environment and restart Rin:

```dotenv
RIN_TOOLS_ENABLED=1
RIN_NATIVE_TOOLS=1
RIN_TOOL_PLUGINS=rin_local_tools:register_tools
```

Separate multiple `module:function` entries with commas. Plugin tools are exposed
to authorized turns alongside the built-in tools. A disabled tool runtime or an
unauthorized speaker does not receive them. No new third-party account connection
is created by setting this variable.

## Handler contract

- `handler(args, ctx)` returns JSON-compatible data describing what actually
  happened. Raise an exception for failure; do not report success before the
  action succeeds. Keep results bounded.
- `ctx.user_id` is the runtime's canonical owner. Use it for personal records;
  do not accept a model-supplied owner id to select someone else's data.
- `ctx.permissions` contains the existing file read/write boundaries. File
  handlers must enforce those boundaries using `tools.permissions` helpers.
  Registry membership does not automatically restrict arbitrary Python file IO.
- Set `side_effects=True` for mutations. The task loop can then avoid repeating
  a successful identical action within the same task.
- Set `requires_confirmation=True` for actions that need a review step, such
  as deleting records or sending messages. Confirmations show the tool name and
  arguments; private-turn audit redaction applies to plugin calls too.
- Credentials belong in local configuration, never in a tool schema, model
  argument, returned data, or error message. Implement authorization appropriate
  to the integration inside its handler.

## Supported argument schemas

The top-level schema must have `type: object`. Supported validation keywords are
`type` (including a list of types), `properties`, `required`,
`additionalProperties`, `items`, `enum`, `minimum`, `maximum`, `minLength`,
`maxLength`, `minItems`, and `maxItems`. Child schemas may also be `true` or
`false`. Documentation keywords `title`, `description`, `default`, `examples`,
and `$comment` are accepted; defaults are descriptive and are not inserted.

Unsupported schema keywords are rejected at registration. Arguments must be
finite JSON data within the executor's size and nesting limits. Numeric bounds,
string lengths, array lengths, and nested fields are validated before execution.
Conditional requirements such as "title is required for action=add" belong in
the handler. For tests and further examples, see `tests/test_tool_plugins.py`
and `tools/productivity.py`.
