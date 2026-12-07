"""Tool registry: the only actions the model can take, with argument validation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Callable


class ToolError(Exception):
    """A tool failed. `transient=True` means a retry may help (network, timeout)."""

    def __init__(self, message: str, *, transient: bool = False):
        super().__init__(message)
        self.transient = transient


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]              # JSON Schema (subset, see validate_args)
    fn: Callable[..., dict[str, Any]]       # returns a JSON-serialisable dict
    needs_approval: bool = False            # a human must approve each call
    terminal: bool = False                  # a successful call ends the run
    cost_usd: float = 0.0                   # booked before the call (reserved against the cap)
    guard: Callable[..., str | None] | None = None   # fixed rule checked before approval and execution; returns the objection

    def spec(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
}


def validate_args(schema: dict[str, Any], args: Any, path: str = "") -> list[str]:
    """Check `args` against a JSON Schema subset. Returns a list of problems (empty = valid).

    Supported: type, properties, required, additionalProperties=false, enum,
    minimum, maximum, minLength, maxLength, pattern, items.
    Unknown properties are rejected unless the schema allows them explicitly.
    """
    problems: list[str] = []
    where = path or "arguments"
    expected = schema.get("type")
    if expected:
        allowed = _TYPES[expected]
        is_bool = isinstance(args, bool)
        if not isinstance(args, allowed) or (is_bool and expected in ("integer", "number")):
            return [f"{where}: expected {expected}, got {type(args).__name__}"]
    if "enum" in schema and args not in schema["enum"]:
        problems.append(f"{where}: must be one of {schema['enum']}")
    if isinstance(args, (int, float)) and not isinstance(args, bool):
        if "minimum" in schema and args < schema["minimum"]:
            problems.append(f"{where}: must be >= {schema['minimum']}")
        if "maximum" in schema and args > schema["maximum"]:
            problems.append(f"{where}: must be <= {schema['maximum']}")
    if isinstance(args, str):
        if len(args) < schema.get("minLength", 0):
            problems.append(f"{where}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(args) > schema["maxLength"]:
            problems.append(f"{where}: longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.fullmatch(schema["pattern"], args):
            problems.append(f"{where}: does not match the allowed pattern")
    if isinstance(args, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in args:
                problems.append(f"{where}: missing required field '{name}'")
        for name, value in args.items():
            if name in props:
                problems.extend(validate_args(props[name], value, f"{where}.{name}"))
            elif schema.get("additionalProperties") is not True:
                problems.append(f"{where}: unknown field '{name}'")
    if isinstance(args, list) and "items" in schema:
        for i, item in enumerate(args):
            problems.extend(validate_args(schema["items"], item, f"{where}[{i}]"))
    return problems


def call_key(tool: str, args: dict[str, Any]) -> str:
    """Stable identity of an action. Same tool and same arguments give the same key,
    so a finished action is found again after a restart instead of being repeated."""
    canonical = json.dumps({"tool": tool, "args": args}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class ToolRegistry:
    """Allow-list of tools. Anything not registered here does not exist for the model."""

    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    def check(self, name: str, raw_arguments: str | dict[str, Any] | None) -> tuple[Tool | None, dict[str, Any], list[str]]:
        """Resolve and validate a model tool call. Returns (tool, args, problems)."""
        tool = self._tools.get(name)
        if tool is None:
            return None, {}, [f"unknown tool '{name}'. Allowed tools: {', '.join(self._tools)}"]
        if isinstance(raw_arguments, dict):
            args: Any = raw_arguments
        else:
            try:
                args = json.loads(raw_arguments or "{}")
            except json.JSONDecodeError as exc:
                return tool, {}, [f"arguments are not valid JSON: {exc.msg}"]
        if not isinstance(args, dict):
            return tool, {}, ["arguments must be a JSON object"]
        return tool, args, validate_args(tool.parameters, args)
