"""Exact reviewed Progress class; stdlib imports only."""
import json,os,time
from datetime import datetime,timezone
from contextlib import contextmanager
class Progress:
    """Durable host-stage evidence; END means call returned, not GPU synchronization."""
    def __init__(self, output):
        self.directory = output.parent
        self.started = time.monotonic()
        self.sequence = 0
        self.emit("START", "runner", pid=os.getpid(),
                  timing_scope="Host stage position only; no kernel or model timing claim")

    def emit(self, event, stage, **details):
        self.sequence += 1
        record = {"schema": "GLM53_SAFE_GATE_PROGRESS_V1", "sequence": self.sequence, "event": event, "stage": stage,
                  "utc": datetime.now(timezone.utc).isoformat(), "wall_time_ns": time.time_ns(),
                  "host_elapsed_seconds": time.monotonic()-self.started, **details}
        line = json.dumps(record, sort_keys=True)+"\n"
        with (self.directory/"progress.jsonl").open("a") as stream:
            stream.write(line);stream.flush();os.fsync(stream.fileno())
        temporary = self.directory/"progress.json.tmp"
        with temporary.open("w") as stream:
            stream.write(line);stream.flush();os.fsync(stream.fileno())
        temporary.replace(self.directory/"progress.json")
        print("CHECKPOINT_PROGRESS "+line.rstrip(), flush=True)

    @contextmanager
    def stage(self, name, **details):
        self.emit("BEGIN", name, **details)
        try:
            yield
        except BaseException as error:
            self.emit("ERROR", name, error_type=type(error).__name__, error=str(error), **details)
            raise
        else:
            self.emit("END", name, **details)
