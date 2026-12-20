"""Route a new message and merge explicitly stated railway constraints."""

import re
from functools import lru_cache

from .intent import CUE, decision_turns

DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
CORE = ("departure", "destination", "day")
FIELDS = CORE + ("leaveat", "arriveby", "bookpeople")
SLOTS = {f: "train-" + f for f in FIELDS}
NUM = dict(zip("one two three four five six seven eight nine ten".split(), map(str, range(1, 11))))
NUM_RE = r"(?:10|[1-9]|" + "|".join(NUM) + ")"
POSITION = r"\b(?P<from>from|depart(?:ing)?(?: out of)?|leav(?:e|ing)|origin|starting at)|\b(?P<to>to|arriv(?:e|ing|al)(?: in| at)?|going|headed|towards?|destination|into|bound for|travel(?:l?ing)? to|for)\b"
OTHER = re.compile(
    r"\b(?:hotel|guesthouse|attraction|restaurant|taxi|museum|place to (?:eat|stay)|dine|dinner|lodging)\b"
)
TRAIN = re.compile(r"\b(?:train|station|tr\d{4}|depart\w*|arriv\w*|ticket\w*|rail\w*)\b")


def gold_frame(turn):
    return next(
        (f["state"] for f in turn["frames"] if f["service"] == "train"),
        {"active_intent": "NONE", "slot_values": {}},
    )


def tokens(history, text):
    return " ".join(
        tag + "_" + w
        for tag, sentence in [("u", text)] + list(zip(("prev", "ask"), history))
        for w in re.findall(r"[a-z]+|\d+", sentence.lower())
    )


def fit_routers(development):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC
    from threadpoolctl import threadpool_limits

    examples = [
        (h, q, gold_frame(d["turns"][i])["active_intent"])
        for d in development
        for i, h, q in decision_turns(d)
    ]
    fitted = {}
    for mode in ("current", "history"):
        x = [tokens(h if mode == "history" else (), q) for h, q, _ in examples]
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LinearSVC(C=2, random_state=2026),
        )
        with threadpool_limits(limits=2):
            fitted[mode] = model.fit(x, [y for _, _, y in examples])
    return fitted


def heuristic(h, q):
    text = q.lower()
    if not CUE.search(text) and (OTHER.search(text) or not CUE.search(" ".join(h))):
        return "NONE"
    if re.search(r"\b(book|reserve|tickets?|people|passengers?|seats?)\b", text):
        return "book_train"
    return "find_train"


def normalized(s):
    s = s.lower().replace("’", "").replace("'", "").replace("’s", "s")
    s = re.sub(
        r"\bstansted\b(?! airport)",
        "stansted airport",
        s.replace("birmingham, new street", "birmingham new street"),
    )
    return re.sub(
        r"\s+",
        " ",
        s.replace("king s", "kings")
        .replace("bishop s", "bishops")
        .replace("centre of cambridge", "cambridge"),
    ).strip()


@lru_cache(maxsize=4)
def station_pattern(places):
    return re.compile(
        r"\b(?:" + "|".join(re.escape(s) for s in sorted(places, key=len, reverse=True)) + r")\b"
    )


def stations(text, ask, old, places):
    hits = list(station_pattern(frozenset(places)).finditer(text))
    result = {}
    prev = 0
    for m in hits:
        name = m[0]
        before = text[prev : m.start()]
        markers = list(re.finditer(POSITION, before))
        if " as a destination" in text[m.end() : m.end() + 22]:
            slot = "destination"
        elif markers:
            slot = "departure" if markers[-1].lastgroup == "from" else "destination"
        elif len(hits) > 1:
            slot = "destination" if "departure" in result else "departure"
        elif re.search(
            r"where.*(?:from|leav|depart)|depart.*(?:from|station)|origin|point of departure", ask
        ):
            slot = "departure"
        elif old.get("destination") and not old.get("departure"):
            slot = "departure"
        else:
            slot = "destination"
        result[slot] = name
        prev = m.end()
    if len(hits) == 2 and len(result) == 1 and hits[0][0] != hits[1][0]:
        result["destination" if "departure" in result else "departure"] = hits[0][0]
    return result


def constraints(history, q, old, places):
    text = normalized(q)
    ask = normalized(history[-1]) if history else ""
    # A combined user message can contain a second, unrelated task.
    if OTHER.search(text):
        fragments = re.split(r"(?<=[.!?]) +|,? (?:and |i )?also ", text)
        train_parts = [s for s in fragments if not OTHER.search(s) or TRAIN.search(s)]
        if train_parts:
            text = " ".join(train_parts)
    patch = stations(text, ask, old, places)
    days = re.findall(r"\b(?:" + "|".join(DAYS) + r")\b", text)
    if days:
        patch["day"] = days[-1]
    if re.search(r"(?:any time|no time preference|time does not matter)", text) and re.search(
        r"(?:instead|actually|change|forget)", text
    ):
        patch.update(leaveat=None, arriveby=None)
    for m in re.finditer(r"\b([01]?\d|2[0-3])[:.]([0-5]\d)\s*(am|pm)?\b", text):
        hr = int(m[1])
        if m[3]:
            hr = hr % 12 + 12 * (m[3] == "pm")
        before = text[: m.start()]
        markers = list(
            re.finditer(
                r"\b(arriv\w*|reach\w*|get (?:there|in)|by|before|no later|at the destination|leav\w*|depart\w*|after|starting|from)\b",
                before,
            )
        )
        clue = markers[-1][0] if markers else ""
        if not clue:
            if "arriveby" in old or "leaveat" in old:
                continue
            if re.search(r"arriv|be there|get there", ask):
                clue = "arrive"
            elif re.search(r"leav|depart", ask):
                clue = "leave"
            else:
                continue
        slot = "leaveat" if re.match(r"leav|depart|after|starting|from", clue) else "arriveby"
        patch[slot] = f"{hr:02d}:{int(m[2]):02d}"
    match = re.search(
        r"\b("
        + NUM_RE
        + r")\s+(?:of us|people|persons?|passengers?|adults?|travellers?|travelers?|seats?|tickets?)\b",
        text,
    )
    if not match:
        match = re.search(
            r"\bfor\s+(?:a party of |a group of )?(" + NUM_RE + r")\b(?![:.]\d)", text
        )
    if not match and re.search(r"how many|number of (?:people|passengers)", ask):
        match = re.search(r"\b(" + NUM_RE + r")\b(?![:.]\d)", text)
    if match:
        patch["bookpeople"] = NUM.get(match[1], match[1])
    elif re.search(r"\b(?:just me|only me|myself|a single ticket)\b", text):
        patch["bookpeople"] = "1"
    return patch


def advance(old, history, q, action, places, mode="full"):
    if action == "NONE":
        return old.copy(), {}
    state = {} if mode == "no_memory" else old.copy()
    ctx = () if mode == "no_context" else history
    patch = constraints(ctx, q, state, places)
    for k, v in patch.items():
        if mode == "first_write" and k in state:
            continue
        if v is None:
            state.pop(k, None)
        else:
            state[k] = v
    return state, patch


class Memory:
    """Separate railway state from the last explicit day and party size in other domains."""

    def __init__(self):
        self.state = {}
        self.other = {}
        self.rail = False

    def step(self, history, q, proposed, places, mode="full"):
        text = normalized(q)
        if CUE.search(text) or (
            TRAIN.search(text) and station_pattern(frozenset(places)).search(text)
        ):
            self.rail = True
        elif OTHER.search(text) or re.search(
            r"\b(?:a table|a room|nights?|food|hotel|cab|postcode|tourist)\b", text
        ):
            self.rail = False
        if not self.rail and mode not in ("no_scope", "oracle_intent"):
            details = constraints((), q, {}, places)
            self.other.update({k: v for k, v in details.items() if k in ("bookpeople", "day")})
            return "NONE", self.state, {}
        action = proposed
        if (
            mode != "oracle_intent"
            and action == "NONE"
            and re.search(r"\b(?:ticket|passenger|seat)s?\b", text)
        ):
            action = "book_train"
        # Look for explicit references to earlier non-rail requests.
        state, patch = advance(self.state, history, q, action, places, mode)
        if action != "NONE" and mode not in ("no_context", "no_memory"):
            for key, pattern in [
                ("day", r"same day|day (?:of|as) my"),
                ("bookpeople", r"same (?:number|amount|group|people|party)"),
            ]:
                if (
                    not (key in state and mode == "first_write")
                    and key in self.other
                    and key not in patch
                    and re.search(pattern, text)
                ):
                    state[key] = patch[key] = self.other[key]
            if history and re.search(r"^(yes|correct|that.s right|indeed|right)\b", text):
                offer = stations(normalized(history[-1]), "", self.state, places)
                for k, v in offer.items():
                    if k not in state and v not in state.values():
                        state[k] = patch[k] = v
        self.state = state
        return action, state, patch
