"""Safe arithmetic calculator for AI agent tool usage."""

import ast
import operator

MAX_EXPRESSION_LENGTH = 200
MAX_AST_NODES = 100
MAX_ABSOLUTE_VALUE = 1_000_000_000_000


OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression: str) -> float:
    """Evaluate basic arithmetic without executing arbitrary Python code."""

    if not expression.strip():
        raise ValueError("Expression cannot be empty.")

    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(
            f"Expression exceeds maximum length of {MAX_EXPRESSION_LENGTH} characters."
        )

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError("Invalid mathematical expression.") from error

    node_count = sum(1 for _ in ast.walk(tree))

    if node_count > MAX_AST_NODES:
        raise ValueError(
            f"Expression exceeds maximum AST nodes of {MAX_AST_NODES}."
        )

    
    def check_magnitude(value):
        """Reject non-finite or excessively large numeric values."""

        import math

        if not math.isfinite(value):
            raise ValueError("Calculation produced a non-finite result.")

        if abs(value) > MAX_ABSOLUTE_VALUE:
            raise ValueError(
                f"Numeric value exceeds maximum magnitude of {MAX_ABSOLUTE_VALUE}."
            )

        return value
    
    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant):
            if type(node.value) in (int, float):
                return check_magnitude(node.value)

        if isinstance(node, ast.BinOp):
            operation = OPERATORS.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported mathematical operator.")

            left = evaluate(node.left)
            right = evaluate(node.right)

            return check_magnitude(operation(left, right))

        if isinstance(node, ast.UnaryOp):
            operation = OPERATORS.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported unary operator.")

            return check_magnitude(operation(evaluate(node.operand)))

        raise ValueError("Unsupported mathematical expression.")

    try:
        return float(evaluate(tree))
    except ZeroDivisionError as error:
        raise ValueError("Division by zero is not allowed.") from error