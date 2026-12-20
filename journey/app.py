"""Loopback-only dialogue console. It never sends data or places real orders."""

import argparse
import json
import secrets
import sqlite3
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

from field_agent.followup import Orders

from .intent import CODES, LocalPlanner
from .source import CACHE, HOME, OUT, selected, timetable
from .tools import FAULTS, Ledger, Schedule, execute, lookup
from .understand import Memory, fit_routers, tokens


def message(state, match):
    if match["status"] == "clarify":
        needed = {
            "departure": "departure station",
            "destination": "destination",
            "day": "day of the week",
        }
        return "Which " + " and ".join(needed[k] for k in match["missing"]) + " would you like?"
    if match["status"] == "empty":
        return "No train matches all constraints. Please change the route, day or time."
    trip = match["item"]
    summary = f"{trip['trainID']} from {trip['departure']} at {trip['leaveAt']} to {trip['destination']} at {trip['arriveBy']} on {trip['day']}. {trip['price']} per person."
    return summary + (
        " Review the simulated fare before confirming."
        if state.get("bookpeople")
        else " How many tickets would you like?"
    )


class Session:
    def __init__(self, router, schedule, ledger, planner=None):
        self.planner = planner
        self.router = router
        self.schedule = schedule
        self.ledger = ledger
        self.orders = Orders()
        self.memory = Memory()
        self.last = ()
        self.pending = None

    def speak(self, q, fault):
        action = self.router(self.last, q)
        decision, state, patch = self.memory.step(self.last, q, action, self.schedule.places)
        self.pending = None
        if decision == "NONE":
            text = "Please specify a train request. No reservation has been made."
            response = dict(text=text, action=decision, state=state, patch=patch, trace=[])
        else:
            found = lookup(self.schedule, state)
            text = message(state, found)
            response = dict(
                text=text,
                action=decision,
                state=state,
                patch=patch,
                trace=[dict(tool="search", result=found["status"], matches=found["matches"])],
                match=found,
            )
            if found["status"] == "found" and state.get("bookpeople"):
                rid = secrets.token_hex(12)
                # Preview is read only. A new turn invalidates the previous confirmation.
                from .tools import quote

                preview = quote(found, state["bookpeople"])
                self.pending = (rid, state.copy(), fault, preview)
                response.update(request=rid, price=preview)
                response["trace"].append(dict(tool="quote", result="preview", args=preview))
        self.last = (q, text)
        return response

    def confirm(self, rid):
        if not self.pending or self.pending[0] != rid:
            raise ValueError("预览已失效，请重新查询。")
        _, params, fault, preview = self.pending
        run = execute(
            self.schedule,
            self.ledger,
            rid,
            params,
            fault,
            approved=True,
            confirm_price=preview,
            propose=self.planner,
        )
        if run.get("price") and run["price"] != preview:
            raise RuntimeError("Preview changed")
        result = dict(
            text={
                "done": "已核验本地模拟凭证。",
                "blocked": "本地模拟请求被拒绝，已停止写入。",
                "interrupted": "写入后中断，请从本机检查点恢复。",
                "exhausted": "已用完查询重试次数，本次停止。",
            }.get(run["status"], "本次模拟已停止。"),
            action=run["status"],
            state=params,
            trace=run["trace"],
            writes=len(self.ledger.receipts(rid)),
            receipt=run.get("receipt"),
        )
        if run["status"] == "interrupted":
            result["request"] = rid
        return result


def traces():
    locations = {}
    path = CACHE / "dialogues.jsonl"
    if path.exists():
        with path.open("rb") as f:
            while True:
                start = f.tell()
                line = f.readline()
                if not line:
                    break
                x = json.loads(line)
                locations[x["dialogue"], x["mode"]] = (start, x["final"]["final"])
    return path, locations


def serve(port, live):
    CACHE.mkdir(exist_ok=True, parents=True)
    ledger = Ledger(CACHE / "local.sqlite")
    schedule = Schedule(timetable())
    planner = None
    if live:
        from .plan_eval import ToolModel

        llm = LocalPlanner()
        planner = ToolModel(llm=llm, compact=True)

        def route(h, q):
            return CODES[llm.predict(h, q)]
    else:
        model = fit_routers(selected("dev"))["history"]

        def route(h, q):
            return str(model.predict([tokens(h, q)])[0])

    path, index = traces()
    sessions = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, content, status=200, mime="application/json"):
            raw = (
                content
                if isinstance(content, bytes)
                else json.dumps(content, ensure_ascii=False).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def permitted(self):
            allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
            return self.headers.get("Host") in allowed and self.headers.get("Origin") in (
                {"http://" + x for x in allowed} | {None}
            )

        def do_GET(self):
            if not self.permitted():
                return self.reply({}, 403)
            url = urlsplit(self.path)
            if url.path == "/":
                return self.reply((HOME / "index.html").read_bytes(), mime="text/html")
            if url.path == "/chart.svg":
                return self.reply((OUT / "overview.svg").read_bytes(), mime="image/svg+xml")
            if url.path == "/cases":
                return self.reply(
                    dict(
                        model="Qwen2.5 1.5B · CPU" if live else "TF-IDF + LinearSVC · CPU",
                        cases=[
                            dict(id=k, full=ok, baseline=index[k, "rules"][1])
                            for (k, m), (i, ok) in index.items()
                            if m == "full"
                        ],
                    )
                )
            if url.path == "/case":
                query = parse_qs(url.query)
                key = (query.get("id", [""])[0], query.get("mode", ["full"])[0])
                if key in index:
                    with path.open("rb") as f:
                        f.seek(index[key][0])
                        return self.reply(f.readline())
            return self.reply({}, 404)

        def do_POST(self):
            if not self.permitted() or self.headers.get_content_type() != "application/json":
                return self.reply({}, 403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("请求长度不合法。")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("请求格式不合法。")
                key = data.get("session")
                if self.path == "/new":
                    if len(sessions) >= 64:
                        sessions.pop(next(iter(sessions)))
                    key = secrets.token_hex(14)
                    sessions[key] = Session(route, schedule, ledger, planner)
                    return self.reply(dict(session=key))
                if key not in sessions:
                    raise ValueError("会话已结束，请新建对话。")
                session = sessions[key]
                if self.path == "/confirm":
                    return self.reply(session.confirm(data.get("request")))
                q = str(data.get("q", "")).strip()
                fault = data.get("fault", "clean")
                if not 0 < len(q) <= 400 or fault not in FAULTS:
                    raise ValueError("请检查问题或故障类型。")
                if self.path == "/orders":
                    return self.reply(session.orders.ask(q))
                if self.path == "/rail":
                    return self.reply(session.speak(q, fault))
                return self.reply({}, 404)
            except (ValueError, TypeError, ArithmeticError, sqlite3.Error) as e:
                self.reply(dict(error=str(e)), 400)

    print(f"http://127.0.0.1:{port}", flush=True)
    try:
        with HTTPServer(("127.0.0.1", port), Handler) as server:
            server.serve_forever()
    finally:
        ledger.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    serve(args.port, args.live)
