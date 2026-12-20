"""Standard-library adapter for a split's generator rows and shared message table."""

from pathlib import Path
import json


class Pool:
    def __init__(self, directory):
        self.directory = Path(directory)
        with (self.directory / "mail.jsonl").open() as f:
            self.mail = [json.loads(line) for line in f]

    def rows(self):
        with (self.directory / "rows.jsonl").open() as f:
            for line in f:
                yield json.loads(line)

    def materialize(self, row, refs):
        # Check membership before dereferencing. Other rows can include future mail.
        allowed = set(row["pool"])
        refs = list(refs)
        if any(type(i) is not int or i not in allowed for i in refs) or len(
            set(refs)
        ) != len(refs):
            raise ValueError("Invalid or duplicate selection")
        return [self.mail[i] for i in refs]

    def student(self, row, refs):
        return dict(
            **row["situation"],
            additional_history=[
                {k: m[k] for k in ["time", "sender", "subject", "text"]}
                for m in self.materialize(row, refs)
            ],
        )
