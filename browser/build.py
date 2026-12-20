"""Build a self-contained demo from local files, using only the standard library."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def text(name):
    return (
        ((ROOT.parent if name == "LICENSE" else ROOT) / name)
        .read_text(encoding="utf-8")
        .strip()
    )


def build():
    presets = json.dumps(json.loads(text("presets.json")), separators=(",", ":"))
    backend = "\n".join(map(text, ("engine.js", "study.js", "table.js", "worker.js")))
    ui = text("table.js") + "\n" + text("ui.js")
    html = text("page.html")
    for key, value in {
        "APP_STYLE": text("style.css"),
        "BACKEND": backend,
        "PAGE_JS": ui,
        "DATA": presets.replace("<", r"\u003c"),
    }.items():
        placeholder = f"/*{key}*/"
        if html.count(placeholder) != 1 or re.search(
            r"</(script|style)", value, re.IGNORECASE
        ):
            raise ValueError(f"Unsafe or missing placeholder for {key}")
        html = html.replace(placeholder, "\n" + value + "\n")
    return html.replace("</body>", "<!--\n" + text("LICENSE") + "\n-->\n</body>") + "\n"


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "docs/index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(), encoding="utf-8")
