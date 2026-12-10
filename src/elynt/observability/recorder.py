from collections import defaultdict

from elynt.core.models import RunEvent, RunMetrics


class RunRecorder:
    """In-memory event recorder useful for diagnostics and tests."""

    def __init__(self) -> None:
        self._events: dict[str, list[RunEvent]] = defaultdict(list)

    def __call__(self, event: RunEvent) -> None:
        self._events[event.run_id].append(event.model_copy(deep=True))

    def events_for(self, run_id: str) -> list[RunEvent]:
        return [event.model_copy(deep=True) for event in self._events.get(run_id, [])]

    def clear(self, run_id: str | None = None) -> None:
        if run_id is None:
            self._events.clear()
        else:
            self._events.pop(run_id, None)


class RunMetricsRecorder:
    """Keep terminal numeric metrics only; never retain prompts or tool payloads."""

    def __init__(self) -> None:
        self._metrics: dict[str, RunMetrics] = {}

    def __call__(self, event: RunEvent) -> None:
        if event.type == "run.completed" and event.result is not None:
            self._metrics[event.run_id] = event.result.metrics.model_copy(deep=True)
        elif event.type in {"run.failed", "run.cancelled"}:
            data = event.data.get("metrics")
            if isinstance(data, dict):
                self._metrics[event.run_id] = RunMetrics.model_validate(data)

    def metrics_for(self, run_id: str) -> RunMetrics | None:
        metrics = self._metrics.get(run_id)
        return metrics.model_copy(deep=True) if metrics is not None else None

    def clear(self, run_id: str | None = None) -> None:
        if run_id is None:
            self._metrics.clear()
        else:
            self._metrics.pop(run_id, None)
