"""LangChain tool wrapper for the safe calculator."""

from langchain_core.tools import tool

from tools.calculator import calculate


@tool
def calculator_tool(expression: str) -> str:
    """Calculate a basic arithmetic expression safely.

    Use this tool for addition, subtraction, multiplication,
    division, and expressions containing parentheses.
    """
    result = calculate(expression)
    return str(result)