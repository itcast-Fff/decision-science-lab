"""A small local next-action selector. Gold states never cross this interface."""

import re

CUE = re.compile(r"\b(?:trains?|rail(?:way)?|tickets?|tr\d{4})\b", re.I)
CODES = {"F": "find_train", "B": "book_train", "N": "NONE"}
INSTRUCTION = """Route the customer's current message. Output F for railway search, itinerary details, a constraint or fare request. B for making or changing a train reservation or giving passenger count. N for other services, goodbyes or no railway task. A question about timetable or cost alone is F. Only return F, B, or N."""


def decision_turns(dialogue):
    history = []
    for t in dialogue["turns"]:
        if t["speaker"] == "USER":
            yield int(t["turn_id"]), tuple(history[-2:]), t["utterance"]
        history.append(t["utterance"])


def probe(dialogue):
    turns = list(decision_turns(dialogue))
    return next(
        (t for t in turns[1:] if CUE.search(" ".join(t[1]))),
        turns[1] if len(turns) > 1 else turns[0],
    )


class LocalPlanner:
    def __init__(self, threads=4):
        from llama_cpp import Llama, LlamaGrammar

        from metric_lens.model import download

        self.model = Llama(
            model_path=str(download("1.5")),
            n_ctx=1024,
            n_threads=threads,
            n_threads_batch=threads,
            n_gpu_layers=0,
            seed=42,
            verbose=False,
        )
        self.grammar = LlamaGrammar.from_string('root ::= "F" | "B" | "N"', verbose=False)

    def predict(self, history, text):
        prefix = (
            f"Previous customer: {history[0][:300]}\nPrevious assistant: {history[1][:300]}\n"
            if history
            else ""
        )
        reply = self.model.create_chat_completion(
            messages=[
                dict(role="system", content=INSTRUCTION),
                dict(role="user", content=prefix + "Current customer: " + text[:400]),
            ],
            temperature=0,
            max_tokens=2,
            grammar=self.grammar,
        )
        return reply["choices"][0]["message"]["content"].strip()
