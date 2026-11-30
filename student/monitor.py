"""Live execution monitoring."""

import time
from pathlib import Path


class LiveMonitor:

    def __init__(self, task, model):
        self.task = task
        self.model = model
        self.started = time.monotonic()
        self.files = set()

    def emit(self, event, **fields):
        print(
            f"[{self.task.project}][{event}] "
            f"{fields.get('message', '')}",
            flush=True
        )

    def start(self):
        self.emit(
            "START",
            message=f"Budget: {self.model.token_limit:,} tokens"
        )

    def check_test_changes(self):
        directory = (
            Path(self.task.workspace)
            / self.task.new_tests_dir
        )

        current = {
            path.relative_to(directory).as_posix()
            for path in directory.rglob("test_*.py")
            if path.is_file()
        }

        for name in sorted(current - self.files):
            self.emit("NEW TEST", message=name)

        self.files = current

    def progress(self):
        usage = self.model.usage()
        elapsed = time.monotonic() - self.started

        self.emit(
            "STATUS",
            message=(
                f"Calls={usage['model_calls']} | "
                f"Tokens={self.model.total_tokens:,}/"
                f"{self.model.token_limit:,} | "
                f"Files={len(self.files)} | "
                f"Time={elapsed:.0f}s"
            )
        )

    def finish(self, status):
        self.check_test_changes()
        self.progress()
        self.emit("FINISH", message=str(status))


class MonitoredModel:

    def __init__(self, model, monitor):
        self._model = model
        self._monitor = monitor

    def __getattr__(self, name):
        return getattr(self._model, name)

    def query(self, messages, **kwargs):
        response = self._model.query(messages, **kwargs)

        self._monitor.progress()

        return response


class MonitoredEnvironment:

    def __init__(self, env, monitor):
        self._env = env
        self._monitor = monitor

    def __getattr__(self, name):
        return getattr(self._env, name)

    def execute(self, action, *args, **kwargs):
        result = self._env.execute(
            action, *args, **kwargs
        )

        self._monitor.check_test_changes()

        return result