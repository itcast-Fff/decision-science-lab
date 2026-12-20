"""Shared I/O for three independent, public-data studies."""
import json
from pathlib import Path
from urllib.request import urlopen
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SOURCES = json.loads((ROOT / "sources.json").read_text())
DATA = ROOT / "data"
TEAL, INK, RUST, GREY = "#087d74", "#19364d", "#bd5329", "#728596"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#c5d1d7", "xtick.major.size": 0, "ytick.major.size": 0,
    "svg.fonttype": "none", "svg.hashsalt": "lab-1"
})


def source(filename):
    DATA.mkdir(exist_ok=True)
    dest = DATA / filename
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        with urlopen(SOURCES[filename], timeout=90) as response, tmp.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        tmp.replace(dest)
    return dest


def output(project):
    path = ROOT / project / "results"
    path.mkdir(exist_ok=True)
    return path


def finish(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=.24, metadata={"Date": None})
    plt.close(fig)


def save_json(obj, path):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(path.relative_to(ROOT), obj)
