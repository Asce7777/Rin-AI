"""Bounded decimal arithmetic without eval, imports, or executable expressions."""
from __future__ import annotations

import ast
from decimal import Decimal, DecimalException, localcontext

from tools.registry import ToolDefinition, ToolRegistry, ToolSchema


MAX_DECIMAL_EXPONENT = 1000
MAX_POWER_EXPONENT = 100_000


def calculate(expression: str) -> str:
    expression = expression.strip()
    if not expression or len(expression) > 512:
        raise ValueError("Use a math expression of 1-512 characters.")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError) as error:
        raise ValueError("Invalid math expression.") from error
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("That expression is too complex.")

    def checked(value: Decimal) -> Decimal:
        if not value.is_finite() or (value and not -MAX_DECIMAL_EXPONENT <= value.adjusted() <= MAX_DECIMAL_EXPONENT):
            raise ValueError("Calculation exceeds the supported numeric range.")
        return value

    def visit(node) -> Decimal:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return checked(Decimal(ast.get_source_segment(expression, node).replace("_", "")))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else value.copy_negate()
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            integral = left == left.to_integral_value() and right == right.to_integral_value()
            if isinstance(node.op, ast.Add):
                value = Decimal(int(left) + int(right)) if integral else left + right
            elif isinstance(node.op, ast.Sub):
                value = Decimal(int(left) - int(right)) if integral else left - right
            elif isinstance(node.op, ast.Mult):
                value = Decimal(int(left) * int(right)) if integral else left * right
            elif isinstance(node.op, ast.Div):
                if integral and right and int(left) % int(right) == 0:
                    value = Decimal(int(left) // int(right))
                else:
                    value = left / right
            elif isinstance(node.op, (ast.FloorDiv, ast.Mod)):
                if not right:
                    raise ValueError("Division by zero is undefined.")
                # A rounded decimal quotient can cross an integer boundary;
                # subtracting large rounded products can also destroy a small
                # remainder. Integer ratios keep floor/mod correct and bounded.
                left_num, left_den = left.as_integer_ratio()
                right_num, right_den = right.as_integer_ratio()
                numerator, denominator = left_num * right_den, left_den * right_num
                quotient = numerator // denominator
                if isinstance(node.op, ast.FloorDiv):
                    value = Decimal(quotient)
                else:
                    remainder = numerator - quotient * denominator
                    value = Decimal(remainder) / Decimal(left_den * right_den)
            elif isinstance(node.op, ast.Pow):
                if right != right.to_integral_value() or right.copy_abs() > MAX_POWER_EXPONENT:
                    raise ValueError(f"Powers require an integer exponent between {-MAX_POWER_EXPONENT} and {MAX_POWER_EXPONENT}.")
                exponent = int(right)
                if left and left.copy_abs() != 1:
                    # Bound the result before allocating a large integer or
                    # asking Decimal to compute an impractically large power.
                    magnitude = left.copy_abs().log10() * exponent
                    if magnitude > MAX_DECIMAL_EXPONENT + 1 or magnitude < -MAX_DECIMAL_EXPONENT - 1:
                        raise ValueError("Calculation exceeds the supported numeric range.")
                if exponent >= 0 and left == left.to_integral_value() and (left or exponent):
                    value = Decimal(pow(int(left), exponent))
                else:
                    value = left ** exponent
            else:
                raise ValueError("Supported operators: + - * / // % **.")
            return checked(value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name not in {"sqrt", "abs", "round", "min", "max"} or not 1 <= len(node.args) <= 10:
                raise ValueError("Supported functions: sqrt, abs, round, min, max.")
            values = [visit(arg) for arg in node.args]
            if name == "sqrt" and len(values) == 1:
                return checked(values[0].sqrt())
            if name == "abs" and len(values) == 1:
                return values[0].copy_abs()
            if name == "round" and len(values) in {1, 2}:
                places = values[1] if len(values) == 2 else Decimal(0)
                if places != places.to_integral_value() or abs(places) > 20:
                    raise ValueError("Rounding places must be an integer between -20 and 20.")
                with localcontext() as rounding:
                    rounding.prec = max(50, values[0].adjusted() + 1 + max(0, int(places)))
                    return checked(values[0].quantize(Decimal(1).scaleb(-int(places))))
            if name in {"min", "max"}:
                return min(values) if name == "min" else max(values)
            raise ValueError("Wrong number of function arguments.")
        raise ValueError("Only numbers, arithmetic, and the listed math functions are allowed.")

    try:
        with localcontext() as context:
            context.prec = 50
            value = checked(visit(tree.body))
            if not value:
                return "0"
            # normalize() applies the decimal context again, which would round
            # an exact large integer returned by floor division while printing.
            rendered = format(value, "f")
            return rendered.rstrip("0").rstrip(".") if "." in rendered else rendered
    except DecimalException as error:
        raise ValueError("Undefined calculation, division by zero, or unsupported numeric range.") from error


def register_calculator_tool(registry: ToolRegistry) -> None:
    registry.register(ToolDefinition(
        schema=ToolSchema(name="calculate",
            description="Calculate exact integer arithmetic (up to 1001 digits), or decimals with 50 significant digits. Supports + - * / // % ** and sqrt, abs, round, min, max, with bounded powers and result sizes. Use the returned result for numerical answers instead of guessing. ** is exponentiation; % is modulo, not percentage.",
            args_schema={"type": "object", "additionalProperties": False, "properties": {
                "expression": {"type": "string", "minLength": 1, "maxLength": 512},
            }, "required": ["expression"]}),
        handler=lambda args, _ctx: {"expression": args["expression"], "result": calculate(args["expression"])},
        summarize=lambda data: data["result"],
    ))
