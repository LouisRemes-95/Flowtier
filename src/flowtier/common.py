from collections.abc import Generator
from contextlib import contextmanager
from time import perf_counter

from rich.console import Console

console = Console(stderr=True)


class UserError(Exception):
    pass


@contextmanager
def timed(name: str) -> Generator[None]:
    start = perf_counter()
    yield
    elapsed = perf_counter() - start
    console.print(f"[green]✓[/green] {name}: {elapsed:.3f} s")
