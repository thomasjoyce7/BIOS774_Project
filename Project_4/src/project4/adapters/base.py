"""Synchronous adapter interface for one-allocation sequential execution."""
from typing import Protocol
from ..contracts import ExecutionResult, TaskSpec


class SpecialistAdapter(Protocol):
    def execute(self, task: TaskSpec, *, request, runtime, directory, parents, input_hashes=None) -> ExecutionResult: ...
