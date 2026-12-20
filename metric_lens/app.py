"""Loopback-only analytics demo with deterministic replay or live CPU inference."""

import argparse
import csv
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from engine import Clarify, connect, execute, plan_for
from model import ROOT, MetricPlanner


def replay_data():
    traces = {}
    for stem in ("metric_1.5", "challenge_metric_1.5"):
        with (ROOT / f"results/{stem}.csv").open(encoding="utf8") as f:
            traces.update({r["question"]: r["prediction"] for r in csv.DictReader(f)})
    return traces


class Assistant:
    def __init__(self, live=None):
        self.db = connect()
        self.live = live
        self.traces = {} if live else replay_data()

    def ask(self, question):
        method = "指标词典"

        def infer(q):
            nonlocal method
            if self.live:
                method = "Qwen 1.5B · 实时推理"
                return self.live(q)
            if q in self.traces:
                method = "Qwen 1.5B · 已录制输出"
                return self.traces[q]
            raise Clarify("回放模式仅覆盖示例和词典。请选用明确的指标名，或使用 --live 启动模型。")

        try:
            plan = plan_for(question, infer)
            return dict(source=method, **execute(self.db, plan))
        except Clarify as exc:
            return {"clarify": str(exc)}


class Handler(BaseHTTPRequestHandler):
    def respond(self, payload, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        doc = (ROOT / "index.html").read_text(encoding="utf8")
        mode = "本地实时 · Qwen 1.5B" if self.server.assistant.live else "离线回放 · 词典可用"
        self.respond(doc.replace("{{mode}}", mode).encode(), "text/html")

    def do_POST(self):
        if self.path != "/ask" or self.headers.get_content_type() != "application/json":
            self.send_error(400)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size < 4096:
                self.send_error(413)
                return
            text = json.loads(self.rfile.read(size))["question"]
            if not isinstance(text, str):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
            return
        response = self.server.assistant.ask(text)
        self.respond(json.dumps(response, ensure_ascii=False).encode(), "application/json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--weights")
    parser.add_argument("--ask")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    bot = Assistant(MetricPlanner(path=args.weights) if args.live else None)
    try:
        if args.ask:
            print(json.dumps(bot.ask(args.ask), ensure_ascii=False, indent=2))
            return
        with HTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.assistant = bot
            print(f"http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
    finally:
        bot.db.close()


if __name__ == "__main__":
    main()
