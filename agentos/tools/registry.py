from typing import Callable


class Tool:
    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict,
        fn: Callable[..., str],
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.fn = fn

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def validate(self, arguments: dict) -> None:
        props = self.parameters.get("properties", {})
        required = self.parameters.get("required", [])
        for key in required:
            if key not in arguments:
                raise ValueError(f"missing required argument: {key}")
        for key, value in arguments.items():
            expected = props.get(key, {}).get("type")
            if expected == "string" and not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
            if expected == "number" and not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be a number")

    def run(self, arguments: dict) -> str:
        self.validate(arguments)
        return str(self.fn(**arguments))


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict]:
        return [tool.schema() for tool in self._tools.values()]

    def execute(self, name: str, arguments: dict) -> str:
        if name not in self._tools:
            raise ValueError(f"unknown tool: {name}")
        return self._tools[name].run(arguments)
