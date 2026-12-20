"""Constrained semantic parsing. No records or SQL are sent to the model."""

from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent
REVISIONS = {
    "0.5": "9217f5db79a29953eb74d5343926648285ec7e67",
    "1.5": "91cad51170dc346986eccefdc2dd33a9da36ead9",
}
PROMPT = """你把电商问题转为两个字符。第一个字符是指标编号，第二个是分组。
0 下单总笔数
1 成功签收单数
2 晚到单数
3 晚到率，延迟送达占比
4 准时率，按期送达占比
5 取消单数
6 取消率
7 商品销售总额，GMV，不含运费
8 运费总额
9 客单价，每单平均货值
X 其他或无法确定
分组 T=合计一个值（含指定某个州），M=逐月趋势，S=各州或州排名。
示例：
上半年逐月确认收货的数量 → 1M
去年哪些州的邮资最高 → 8S
SP州有几成送迟了 → 3T
全年的商品收入是多少 → 7T
各州下单数 → 0S
逐月看撤销的订单比例 → 6M
只返回两个字符。"""


def download(size):
    filename = f"qwen2.5-{size}b-instruct-q4_k_m.gguf"
    dest = ROOT / "models" / filename
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        url = f"https://huggingface.co/Qwen/Qwen2.5-{size}B-Instruct-GGUF/resolve/{REVISIONS[size]}/{filename}"
        part = dest.with_suffix(".part")
        urlretrieve(url, part)
        with part.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("Expected a GGUF model")
        part.replace(dest)
    return dest


class Planner:
    def __init__(self, size="1.5", path=None, threads=5):
        from llama_cpp import Llama, LlamaGrammar

        self.llm = Llama(
            model_path=str(path or download(size)),
            n_ctx=1024,
            n_threads=threads,
            n_threads_batch=threads,
            verbose=False,
            seed=42,
        )
        self.grammar = LlamaGrammar.from_string("root ::= [0-9X] [TMS]", verbose=False)

    def __call__(self, question):
        response = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": question + " →"},
            ],
            max_tokens=3,
            temperature=0,
            grammar=self.grammar,
        )
        return response["choices"][0]["message"]["content"].strip()


LABELS = (
    "下单量",
    "签收量",
    "晚到量",
    "晚到率",
    "准时率",
    "取消量",
    "取消率",
    "销售额",
    "运费",
    "客单价",
    "其他",
)
LABEL_PROMPT = """任务是提取用户想看的一个统计指标。忽略具体时间、地点和分组。
可选答案：下单量、签收量、晚到量、晚到率、准时率、取消量、取消率、销售额、运费、客单价、其他。
用户问有多少笔时选择“量”，问占比时选择“率”。销售额指商品总收入，不含运费。客单价指平均每笔商品收入。
只输出指标名称。"""


class MetricPlanner(Planner):
    def __init__(self, size="1.5", path=None, threads=5):
        from llama_cpp import LlamaGrammar

        super().__init__(size, path, threads)
        choices = " | ".join(f'"{name}"' for name in LABELS)
        self.grammar = LlamaGrammar.from_string(f"root ::= {choices}", verbose=False)

    def __call__(self, question):
        response = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": LABEL_PROMPT},
                {"role": "user", "content": question},
            ],
            max_tokens=9,
            temperature=0,
            grammar=self.grammar,
        )
        label = response["choices"][0]["message"]["content"].strip()
        return str(LABELS.index(label)) if label in LABELS[:-1] else "X"
