"""Build a local, self-contained report from the published aggregate outputs."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(project, name):
    with (ROOT / project / "results" / f"{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def build():
    data = dict(growth=read("growth", "policy_test"), search=read("search", "groups"),
                queue=read("moderation", "capacity"), baseline=read("moderation", "test")[0])
    layout = (ROOT / "dashboard.tpl").read_text(encoding="utf8")
    html = layout.replace("{{results}}", json.dumps(data, separators=(",", ":")))
    (ROOT / "dashboard.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    build()
