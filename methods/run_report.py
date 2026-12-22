# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class StageOutcome:
    degraded: tuple[str, ...] = ()
    details: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"degraded": list(self.degraded), "details": self.details}


class StageFailed(RuntimeError):
    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        attach_details(self, details or {})

    @property
    def details(self) -> dict:
        return attached_details(self) or {}


def attach_details(error: BaseException, details: dict) -> None:
    error._run_report_details = details


def attached_details(error: BaseException) -> dict | None:
    return getattr(error, "_run_report_details", None)


def describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


class RunReport:
    def __init__(self, run_dir: str):
        self._run_dir = Path(run_dir)
        self.path = self._run_dir / "run_report.json"
        self.path.unlink(missing_ok=True)
        self._stages = {}
        self._lock = threading.Lock()

    def completed(self, name: str, ran: bool, outcome: dict) -> None:
        with self._lock:
            ran_earlier = self._stages.get(name, {}).get("state") == "ran"
            self._record(
                name,
                {
                    "state": "ran" if ran or ran_earlier else "reused",
                    "degraded": list(outcome.get("degraded", [])),
                    "details": outcome.get("details", {}),
                },
            )

    def failed(
        self, name: str, error: BaseException, details: dict | None = None
    ) -> None:
        with self._lock:
            self._record(
                name,
                {
                    "state": "failed",
                    "error": describe(error),
                    "details": details or {},
                },
            )

    def _record(self, name: str, record: dict) -> None:
        previous = self._stages.get(name, {})
        attempts = previous.get("failed_attempts", [])
        if previous.get("state") == "failed":
            attempts = [
                *attempts,
                {"error": previous["error"], "details": previous["details"]},
            ]
        if attempts:
            record["failed_attempts"] = attempts
        self._stages[name] = record

    def finish(self, published: bool, tries: int, error: BaseException | None) -> str:
        reasons = [
            f"{name}: {reason}"
            for name, stage in self._stages.items()
            for reason in stage.get("degraded", [])
        ]
        status = "failed" if not published else "degraded" if reasons else "succeeded"
        self._write(
            {
                "status": status,
                "final_pdf": "final_paper.pdf" if published else None,
                "tries": tries,
                "error": None if error is None else describe(error),
                "stages": self._stages,
            }
        )
        if status == "succeeded":
            print(f" >> Run report saved to {self.path}")
            return status
        print("\n" + "=" * 80)
        if status == "degraded":
            print("⚠️ WARNING: the paper was written, but some stages are degraded.")
            for reason in reasons:
                print(f"  {reason}")
        else:
            print(f"❌ Paper generation failed (tries: {tries}).")
            if error is not None:
                print(f"  {describe(error)}")
        print(f"Details: {self.path}")
        print("=" * 80 + "\n")
        return status

    def _write(self, document: dict):
        self._run_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=self._run_dir, prefix=".run_report.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                json.dump(document, tmp, indent=4)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self.path)
        except BaseException:
            os.remove(tmp_path)
            raise
