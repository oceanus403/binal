"""Value constraints usable in ``Annotated`` field metadata."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any


class Range:
    """Require a numeric value to lie within ``[minimum, maximum]``."""

    def __init__(self, minimum: float, maximum: float) -> None:
        self.minimum = minimum
        self.maximum = maximum

    def __repr__(self) -> str:
        return f"Range({self.minimum!r}, {self.maximum!r})"

    def describe(self) -> str:
        return f"value between {self.minimum} and {self.maximum}"

    def check(self, value: Any) -> bool:
        return self.minimum <= value <= self.maximum


class MaxLength:
    """Require ``len(value) <= maximum``."""

    def __init__(self, maximum: int) -> None:
        self.maximum = maximum

    def __repr__(self) -> str:
        return f"MaxLength({self.maximum!r})"

    def describe(self) -> str:
        return f"length at most {self.maximum}"

    def check(self, value: Any) -> bool:
        try:
            return len(value) <= self.maximum
        except TypeError:
            return False


class MinLength:
    """Require ``len(value) >= minimum``."""

    def __init__(self, minimum: int) -> None:
        self.minimum = minimum

    def __repr__(self) -> str:
        return f"MinLength({self.minimum!r})"

    def describe(self) -> str:
        return f"length at least {self.minimum}"

    def check(self, value: Any) -> bool:
        try:
            return len(value) >= self.minimum
        except TypeError:
            return False


class Pattern:
    """Require the whole string to match a regular expression (``fullmatch``)."""

    def __init__(self, pattern: str) -> None:
        self.pattern = pattern
        self._compiled = re.compile(pattern)

    def __repr__(self) -> str:
        return f"Pattern({self.pattern!r})"

    def describe(self) -> str:
        return f"string matching {self.pattern!r}"

    def check(self, value: Any) -> bool:
        return isinstance(value, str) and self._compiled.fullmatch(value) is not None


class Custom:
    """Require a value to satisfy a user-supplied predicate."""

    def __init__(self, validator: Callable[[Any], bool], description: str = "") -> None:
        self.validator = validator
        self.description = description or getattr(
            validator, "__name__", "custom validation"
        )

    def __repr__(self) -> str:
        return f"Custom({self.description!r})"

    def describe(self) -> str:
        return self.description

    def check(self, value: Any) -> bool:
        return self.validator(value)


__all__ = ["Custom", "MaxLength", "MinLength", "Pattern", "Range"]
