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

import hashlib
import json
import os
import shutil
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Stage:
    name: str
    version: str
    inputs: dict[str, str]
    settings: dict
    outputs: tuple[str, ...]
    after: tuple[str, ...] = ()


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


_JUNK_FILE_NAMES = {".DS_Store"}


def _files(directory: Path):
    return (
        file
        for file in directory.rglob("*")
        if file.is_file() and file.name not in _JUNK_FILE_NAMES
    )


def _digest(path: Path) -> str:
    if path.is_dir():
        return _hash(
            sorted(
                (file.relative_to(path).as_posix(), _digest(file))
                for file in _files(path)
            )
        )
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return "missing"


class StageJournal:
    def __init__(self, run_dir: str, resume: bool):
        self._run_dir = Path(run_dir)
        self._path = self._run_dir / "stage_journal.json"
        self._stages = {}
        self._lock = threading.Lock()
        if not resume:
            self._path.unlink(missing_ok=True)
        elif self._path.exists():
            try:
                document = json.loads(self._path.read_text(encoding="utf-8"))
                self._stages = document["stages"]
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f" >> Ignoring unreadable stage journal {self._path}: {error}")

    def run(self, stage: Stage, body: Callable[[], object]) -> bool:
        key = _hash(
            {
                "name": stage.name,
                "version": stage.version,
                "settings": stage.settings,
                "inputs": {
                    label: _digest(Path(path)) for label, path in stage.inputs.items()
                },
                "after": {
                    upstream: self._stages[upstream]["fingerprint"]
                    for upstream in stage.after
                },
            }
        )
        entry = self._stages.get(stage.name)
        if entry is not None:
            if entry["key"] != key:
                print(
                    f" >> Running stage '{stage.name}': inputs, settings or version changed"
                )
            elif entry["outputs"] != self._digest_outputs(stage):
                print(f" >> Running stage '{stage.name}': outputs changed or missing")
            else:
                print(f" >> Reusing completed stage '{stage.name}'")
                return False

        for output in stage.outputs:
            path = self._run_dir / output
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        outcome = body()
        for output in stage.outputs:
            if not (self._run_dir / output).exists():
                raise FileNotFoundError(f"Stage '{stage.name}' did not write {output}")

        outputs = self._digest_outputs(stage)
        with self._lock:
            stages = {
                **self._stages,
                stage.name: {
                    "key": key,
                    "outputs": outputs,
                    "fingerprint": _hash({"key": key, "outputs": outputs}),
                    "outcome": outcome if isinstance(outcome, dict) else {},
                },
            }
            self._save(stages)
            self._stages = stages
        return True

    def outcome(self, name: str) -> dict:
        return self._stages[name].get("outcome", {})

    def _digest_outputs(self, stage: Stage) -> dict[str, str]:
        files = []
        for output in stage.outputs:
            path = self._run_dir / output
            files.extend(_files(path) if path.is_dir() else [path])
        return {
            file.relative_to(self._run_dir).as_posix(): _digest(file) for file in files
        }

    def _save(self, stages: dict):
        fd, tmp_path = tempfile.mkstemp(
            dir=self._run_dir, prefix=".stage_journal.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                json.dump({"stages": stages}, tmp, indent=4)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self._path)
        except BaseException:
            os.remove(tmp_path)
            raise
