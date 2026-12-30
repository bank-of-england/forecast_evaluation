from collections.abc import Callable
from contextvars import ContextVar

# Simulations supply a path-aware formatter without redirecting the application's output streams.
diagnostic_formatter: ContextVar[Callable[[str], str]] = ContextVar("diagnostic_formatter", default=str)


def display_diagnostic(message: str) -> str:
    return diagnostic_formatter.get()(message)
