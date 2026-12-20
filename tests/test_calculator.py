"""Arithmetic accuracy and the calculator's non-executable expression boundary."""
from decimal import localcontext

import pytest

from tools.builtins import build_default_registry
from tools.calculator import calculate
from tools.executor import ToolExecutor
from tools.permissions import ToolPermissions


@pytest.mark.parametrize("expression,expected", [
    ("0.1 + 0.2", "0.3"),
    ("(2 + 3) * 4 - 5 / 2", "17.5"),
    ("-2**2", "-4"),
    ("(-2)**2", "4"),
    ("2**-3", "0.125"),
    ("1_000 + 2.5e2", "1250"),
    ("+3.25", "3.25"),
    ("-0.00", "0"),
    ("abs(-1.25)", "1.25"),
    ("sqrt(144)", "12"),
    ("min(3, 2, -5)", "-5"),
    ("max(-3, 7 / 2, 1)", "3.5"),
    ("round(2.5)", "2"),
    ("round(3.5)", "4"),
    ("round(1.235, 2)", "1.24"),
    ("round(1250, -2)", "1200"),
    ("-7 // 3", "-3"),
    ("7 // -3", "-3"),
    ("-7 % 3", "2"),
    ("7 % -3", "-2"),
    ("5.5 % 0.2", "0.1"),
    ("1e100 % 3", "1"),
    ("-1e100 % 3", "2"),
    ("1e100 % -3", "-2"),
    ("1e100 // 3", str(10**100 // 3)),
    ("-1e100 // 3", str(-(10**100) // 3)),
    ("1e-100 % 3e-100", "0." + "0" * 99 + "1"),
    ("2**1000", str(2**1000)),
    ("(-2)**1001", str((-2)**1001)),
    ("2**1000 + 1", str(2**1000 + 1)),
    ("2**1000 - 1", str(2**1000 - 1)),
    ("2**500 * 2**500", str(2**1000)),
    ("2**1000 / 2", str(2**999)),
    ("2**1000 // 3", str(2**1000 // 3)),
    ("2**1000 % 3", str(2**1000 % 3)),
    ("round(2**1000)", str(2**1000)),
    ("1e1000", "1" + "0" * 1000),
    ("1e-1000", "0." + "0" * 999 + "1"),
])
def test_arithmetic(expression, expected):
    assert calculate(expression) == expected


def test_fifty_digit_decimal_precision_without_binary_float_roundoff():
    assert calculate("1 / 3") == "0." + "3" * 50
    assert calculate("sqrt(2)") == "1.4142135623730950488016887242096980785696718753769"
    with localcontext() as context:
        context.prec = 8
        assert calculate("1 / 3") == "0." + "3" * 50
        assert context.prec == 8


@pytest.mark.parametrize("expression", [
    "", "   ", "1 +", "1\x00+2", "True", "None", "'123'", "1j",
    "[1, 2]", "(1, 2)", "{'a': 1}", "1 < 2", "1 and 2", "1 if True else 2",
    "1 << 2", "2 ^ 3", "sum([1, 2])", "math.sqrt(4)", "sqrt(x=4)",
    "sqrt(1, 2)", "abs(1, 2)", "round(1, 2, 3)", "min()", "max(*[1,2])",
    "(lambda: 1)()", "(x := 3)", "[x for x in range(10)]", "().__class__",
    "1 / 0", "1 // 0", "1 % 0", "sqrt(-1)", "0 ** -1", "0 ** 0",
    "2 ** 4000", "2 ** -4000", "4 ** 0.5", "9 ** 9 ** 9", "round(1, 21)", "round(1, 0.5)",
    "1e1001", "1e-1001", "1e1000 * 10", "1e-1000 / 10", "1e99999999999999999",
    "1.00000001 ** 100001", "2 ** (2 ** 1000)", "(2 ** 1000) ** 1000",
    "1" * 513, "+".join(["1"] * 40), "-" * 80 + "1", "(" * 250 + "1" + ")" * 250,
])
def test_rejects_unsupported_undefined_or_excessive_expressions(expression):
    with pytest.raises(ValueError):
        calculate(expression)


def test_expression_cannot_create_files_or_import_dependencies(tmp_path):
    sentinel = tmp_path / "must-not-exist.txt"
    expression = f"__import__('pathlib').Path({str(sentinel)!r}).write_text('executed')"
    with pytest.raises(ValueError):
        calculate(expression)
    assert not sentinel.exists()


def test_oversized_power_is_rejected_before_integer_power_allocation(monkeypatch):
    def forbidden_power(*args):
        pytest.fail("The output-size bound must reject before computing this power")
    monkeypatch.setattr("tools.calculator.pow", forbidden_power, raising=False)
    with pytest.raises(ValueError, match="numeric range"):
        calculate("2 ** 100000")


def test_large_negative_power_retains_fifty_significant_decimal_digits():
    from decimal import Decimal
    with localcontext() as context:
        context.prec = 50
        expected = format(Decimal(2) ** -1000, "f")
    assert calculate("2 ** -1000") == expected


def test_real_registry_calculator_returns_authoritative_result(tmp_path):
    executor = ToolExecutor(registry=build_default_registry(), permissions=ToolPermissions(
        allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path},
    ))
    result = executor.execute("calculate", {"expression": "19.99 * 3"}, user_prompt="What is the total?")
    assert result.success and result.data == {"expression": "19.99 * 3", "result": "59.97"}
    assert result.summary == "59.97"
    assert not executor.has_side_effects("calculate") and not executor.requires_confirmation("calculate")
    for args in ({}, {"expression": 1}, {"expression": ""}, {"expression": "1" * 513},
                 {"expression": "1 + 1", "precision": 1000}):
        invalid = executor.execute("calculate", args, user_prompt="Calculate")
        assert not invalid.success
    failed = executor.execute("calculate", {"expression": "1 / 0"}, user_prompt="Calculate")
    assert not failed.success and failed.data is None and failed.summary == ""
    large = executor.execute("calculate", {"expression": "2**1000"}, user_prompt="What is 2 to the power of 1000?")
    assert large.success
    assert large.data["result"] == large.summary == str(2**1000)
