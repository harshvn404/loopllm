from agentos.tools.registry import Tool, ToolRegistry


def add_tools(registry: ToolRegistry) -> ToolRegistry:
    registry.register(
        Tool(
            name="calculator",
            description="Evaluate a math expression",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
            fn=lambda expression: eval(expression, {"__builtins__": {}}, {}),
        )
    )
    registry.register(
        Tool(
            name="web_search",
            description="Search the web and return snippets",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            fn=lambda query: f"Mock results for: {query}",
        )
    )
    return registry


def build_tools() -> ToolRegistry:
    return add_tools(ToolRegistry())
