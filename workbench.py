"""A loopback-only view of the order tool, trial design and recorded agent evaluation."""

import argparse
import csv
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

from experiment_lab.study import plan
from field_agent.agent import run
from field_agent.router import replay
from lab_utils import DATA, ROOT


def rows(name):
    with (ROOT / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def design(params):
    p = float(params.get("p", "10")) / 100
    delta = float(params.get("lift", "1")) / 100
    power = float(params.get("power", "80")) / 100
    looks = int(params.get("looks", "1"))
    if looks not in (1, 2, 4, 8) or not 0.5 < power < 1:
        raise ValueError("Invalid design")
    return dict(n=plan(p, delta, 0.05 / looks, power), looks=looks)


def details():
    cases = rows("agent_eval/results/decisions.csv")
    calls = rows("agent_eval/results/calls.csv")
    paired = {}
    for r in cases:
        paired.setdefault(r["id"], {})[r["method"]] = r
    for c in calls:
        paired[c["id"]][c["policy"] + "_call"] = c
    return paired


def route(path, params, infer, live=False):
    if path == "/query":
        question = params.get("q", "")
        if not 0 < len(question) <= 180:
            raise ValueError("请用 180 字以内的中文提问。")
        result = run(question, infer)
        result["origin"] = (
            "业务词典"
            if result["origin"] == "dictionary"
            else ("Qwen 实时推理" if live else "Qwen 录制标签")
        )
        return result
    if path == "/design":
        return design(params)
    if path == "/records":
        return details()
    if path == "/question":
        if not (DATA / "dev.json").exists():
            return dict(text="运行 python -m report_rag.study 后可查看原问题和检索证据。")
        from report_rag.index import chunks, corpus

        page = next((p for p in corpus("dev") if p["id"] == params.get("id")), None)
        if not page:
            raise ValueError("Unknown case")
        doc = {k: s for k, s, _ in chunks(page)}
        return dict(
            text=page["qa"]["question"],
            evidence=doc.get(params.get("key"), ""),
            target=page["qa"]["exe_ans"],
        )
    raise ValueError("Unknown operation")


def serve(port, live):
    infer = replay()
    if live:
        from metric_lens.model import MetricPlanner

        infer = MetricPlanner(threads=3)
    assets = {
        "/": ("workbench.html", "text/html"),
        "/trial.svg": ("experiment_lab/results/comparison.svg", "image/svg+xml"),
        "/eval.svg": ("agent_eval/results/comparison.svg", "image/svg+xml"),
        "/retrieval.svg": ("report_rag/results/comparison.svg", "image/svg+xml"),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            parts = urlsplit(self.path)
            if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                self.send_error(400)
                return
            status = 200
            if parts.path in assets:
                name, mime = assets[parts.path]
                body = (ROOT / name).read_bytes()
            else:
                mime = "application/json"
                try:
                    params = {k: v[0] for k, v in parse_qs(parts.query).items()}
                    value = route(parts.path, params, infer, live)
                except (ValueError, ArithmeticError) as e:
                    status = 400
                    value = {"error": str(e)}
                body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    print(f"http://127.0.0.1:{port}", flush=True)
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    serve(args.port, args.live)
