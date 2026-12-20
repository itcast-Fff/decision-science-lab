"""Ground a constrained local model in a table row, then execute its plan."""

import operator
import re
import statistics

from metric_lens.model import download

OPS = {"SUB": operator.sub, "ADD": operator.add, "MUL": operator.mul, "DIV": operator.truediv}
REDUCERS = {"AVG": statistics.mean, "SUM": sum, "MAX": max, "MIN": min}
PLAN = """You choose a calculator call using ONE evidence row. Answer only OP A B.
Use SUB for a change (newer column minus older column), DIV for a ratio (numerator then denominator), MUL for a product, ADD for two items. For calculations across the entire row use AVG A B, SUM A B, MAX A B or MIN A B. Letters identify columns.
Example: How much did revenue change from 2007 to 2009? A=2009:12 B=2008:14 C=2007:15 -> SUB A C"""
DIRECT = """Answer a numerical question from a row. Return only the final signed number in the stated units. Give ratios as decimals, without a percent sign."""
GRAMMAR = (
    'root ::= ("SUB" | "DIV" | "ADD" | "MUL" | "AVG" | "SUM" | "MAX" | "MIN") " " [A-J] " " [A-J]'
)
NUMBER = 'root ::= "-"? [0-9]+ ("." [0-9]+)?'


def number(s):
    v = re.search(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(v[0]) if v else None


def cells(page, key):
    i = int(key.split("_")[1])
    row = page["table"][i]
    return [(h, number(v)) for h, v in zip(page["table"][0][1:], row[1:])]


def evidence(page, question, key):
    fields = cells(page, key)
    row = page["table"][int(key.split("_")[1])][0]
    text = " | ".join(f"{chr(65 + i)}={h[:60]}:{v}" for i, (h, v) in enumerate(fields))
    return f"Question: {question[:480]}\nRow: {row[:120]}\n{text}"


def select_row(ids):
    return next((key for key in ids if key.startswith("table_") and key != "table_0"), None)


def formula(fields, plan):
    parts = plan.split()
    if len(parts) != 3:
        raise ValueError("invalid call")
    op, a, b = parts
    values = [v for _, v in fields]
    if op in REDUCERS:
        present = [v for v in values if v is not None]
        if not present:
            raise ValueError("empty row")
        return REDUCERS[op](present)
    letters = [chr(65 + i) for i, v in enumerate(values) if v is not None]
    if op not in OPS or a == b or a not in letters or b not in letters:
        raise ValueError("invalid arguments")
    return OPS[op](values[ord(a) - 65], values[ord(b) - 65])


def rule(question, fields):
    q = question.lower()
    op = "SUB"
    for pattern, name in [
        ("average|mean", "AVG"),
        ("highest|maximum|largest", "MAX"),
        ("lowest|minimum|least", "MIN"),
        ("change|difference|increase|decrease", "SUB"),
        ("ratio|percent|proportion| per |fraction", "DIV"),
        ("sum|total|combined", "SUM"),
    ]:
        if re.search(pattern, q):
            op = name
            break
    ids = [chr(65 + i) for i, (_, v) in enumerate(fields) if v is not None]
    return " ".join([op] + (ids + ["A", "B"])[:2])


def resolve(question, fields, plan, *, check_years=True):
    """Check arguments; repair only a visibly broken call or an unambiguous year pair."""
    try:
        formula(fields, plan)
    except (ValueError, ZeroDivisionError):
        plan = rule(question, fields)
    if check_years and plan.startswith("SUB "):
        years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
        matches = [
            (y, chr(65 + i))
            for i, (h, v) in enumerate(fields)
            for y in years
            if y in h and v is not None
        ]
        if len(years) == len(matches) == 2 and len(set(y for y, _ in matches)) == 2:
            plan = "SUB " + " ".join(c for _, c in sorted(matches, reverse=True))
    return plan


class Reader:
    def __init__(self, path=None, threads=4):
        from llama_cpp import Llama, LlamaGrammar

        self.model = Llama(
            model_path=str(path or download("1.5")),
            n_threads=threads,
            n_threads_batch=threads,
            n_ctx=1536,
            n_gpu_layers=0,
            seed=42,
            verbose=False,
        )
        self.grammars = {
            m: LlamaGrammar.from_string(g, verbose=False)
            for m, g in [("plan", GRAMMAR), ("direct", NUMBER)]
        }

    def generate(self, system, content, mode=None, limit=18):
        ans = self.model.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
            max_tokens=limit,
            temperature=0,
            grammar=self.grammars.get(mode),
        )
        return ans["choices"][0]["message"]["content"].strip()

    def call(self, mode, content):
        return self.generate(PLAN if mode == "plan" else DIRECT, content, mode)
