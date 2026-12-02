"""Record actual CLI input/output in asciicast v2, text, and structured JSON."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
DEMO_FILES = ("alpha.py", "search.py", "feedback.py", "config.json")
QUERY = "защитить сварочный участок занавесом"


def data_hashes(directory):
    return {p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted((directory / "data").iterdir())}


class Recorder:
    def __init__(self, directory):
        self.directory = directory
        self.started = time.monotonic()
        self.timestamp = int(time.time())
        self.events = []
        self.steps = []

    def elapsed(self):
        return round(time.monotonic() - self.started, 6)

    def emit(self, line):
        self.events.append([self.elapsed(), "o", line.replace("\n", "\r\n")])
        print(line, end="", flush=True)

    def step(self, name, args, expected_status, expected_exit=0, payload=None):
        display = shlex.join(["python", "alpha.py", *args])
        raw_input = None
        if payload is not None:
            raw_input = json.dumps(payload, ensure_ascii=False)
            display = "printf '%s\\n' " + shlex.quote(raw_input) + " | " + display
        self.emit(f"\n# {name}\n$ {display}\n")
        lines = []
        with subprocess.Popen([sys.executable, "alpha.py", *args], cwd=self.directory,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as process:
            if raw_input is not None:
                process.stdin.write((raw_input + "\n").encode())
            process.stdin.close()
            for raw_line in process.stdout:
                line = raw_line.decode("utf-8")
                lines.append(line)
                self.emit(line)
            code = process.wait()

        json_lines = [line for line in lines if line.startswith("{")]
        if len(json_lines) != 1:
            raise ValueError(f"{name}: expected one JSON response")
        reply = json.loads(json_lines[0])
        self.emit(f"[код выхода: {code}]\n")
        if code != expected_exit or reply["status"] != expected_status:
            raise ValueError(f"{name}: unexpected exit code or response")
        self.steps.append({"name": name, "command": display, "input": payload,
                           "exit_code": code, "response": reply, "terminal_output": "".join(lines)})
        return reply

    def save(self, output, hashes):
        duration = self.events[-1][0]
        if duration > 180:
            raise ValueError(f"Recording exceeds three minutes: {duration:.2f} s")
        header = {"version": 2, "width": 120, "height": 34, "timestamp": self.timestamp,
                  "title": "LR13 · Поиск и выбор КП", "env": {"TERM": "xterm-256color"}}
        output.mkdir(parents=True, exist_ok=True)
        (output / "walkthrough.cast").write_text(
            "\n".join(json.dumps(event, ensure_ascii=False) for event in (header, *self.events)) + "\n",
            encoding="utf-8")
        (output / "walkthrough.txt").write_text(
            "".join(event[2].replace("\r\n", "\n") for event in self.events), encoding="utf-8")
        (output / "walkthrough.json").write_text(
            json.dumps({"duration_seconds": duration, "steps": self.steps, "data_sha256": hashes,
                        "data_unchanged": True}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        return duration


def run(output):
    with TemporaryDirectory(prefix="lr13-demo-") as temp:
        stage = Path(temp)
        for name in DEMO_FILES:
            shutil.copyfile(HERE / name, stage / name)
        shutil.copytree(HERE / "data", stage / "data")
        hashes = data_hashes(stage)
        config_hash = sha256((stage / "config.json").read_bytes()).hexdigest()
        recorder = Recorder(stage)
        recorder.emit("ЛР 13 · Новый учебный каталог и новый локальный журнал\n")
        found = recorder.step("1. Найти пример по синонимическому запросу", ["search"], "ok",
                              payload={"query": QUERY})
        first = found["results"][0]
        assert first["document_id"] == "D03" and found["mode"] == "lexicon"
        source = recorder.step("2. Открыть источник", ["source", first["document_id"]], "ok")
        assert source["source_ref"] == first["source_ref"] and "восстановить" in source["excerpt"].lower()
        saved = recorder.step("3. Выбрать пример", ["select", first["document_id"]], "recorded")
        confirmed = recorder.step("4. Прочитать сохранённый выбор из SQLite",
                                  ["selection", str(saved["event"]["event_id"])], "recorded")
        assert saved == confirmed and not confirmed["model_updated"]
        invalid = recorder.step("5. Отправить пустой запрос", ["search"], "invalid_query", expected_exit=2,
                                payload={"query": "   "})
        assert invalid["error"] == "empty_query" and not invalid["results"]
        unknown = recorder.step("6. Отправить корректный запрос без совпадений", ["search"], "no_matches",
                                payload={"query": "minimalist abstract poster"})
        assert not unknown["results"] and not unknown["fallback"]
        reserve = recorder.step("7. Смоделировать отказ словаря", ["search", "--simulate-failure"], "fallback",
                                payload={"query": "недостаточное освещение"})
        assert reserve["fallback"] and reserve["mode"] == "baseline" and reserve["results"]
        assert reserve["fallback_reason"] == "lexicon_unavailable"
        assert reserve["versions"]["idf_sha256"] == found["versions"]["idf_sha256"]
        allowed = json.loads((stage / "data/access.json").read_text())["entries"]
        assert all(hit["document_id"] in allowed
                   for call in recorder.steps for hit in call["response"].get("results", []))
        assert data_hashes(stage) == hashes
        assert sha256((stage / "config.json").read_bytes()).hexdigest() == config_hash
        assert {file.name for file in stage.glob("*.json")} == {"config.json"}
        recorder.emit("\nДемонстрация завершена: выбор подтверждён чтением из SQLite, файлы каталога и конфигурации сверены.\n")
        return recorder.save(output, hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    duration = run(args.out.resolve())
    print(f"Сохранена запись: {duration:.2f} с.")
