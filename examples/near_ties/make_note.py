"""Render the note with a vector chart and inspect its text and navigation."""

import csv
import os
from pathlib import Path
import subprocess
import tempfile
from shutil import copyfile

from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from pypdf import PdfReader

BASE = Path(__file__).resolve().parent
INK = "#102A41"
TEAL = "#006B62"
RUST = "#984318"
MUTE = "#435869"
LINE = "#D0DCDD"


def graphic(path):
    with (BASE / "recorded.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["solver"] == "fast"]
    c = Canvas(str(path), pagesize=(480, 151), invariant=1)

    def text(x, y, s, sz=9, color=MUTE, bold=False, right=False):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", sz)
        c.setFillColor(HexColor(color))
        (c.drawRightString if right else c.drawString)(x, y, s)

    def rule(x, y, X, Y, col=LINE, w=0.5):
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(w)
        c.line(x, y, X, Y)

    def key(x, s, color):
        rule(x, 145, x + 12, 145, color, 2.1)
        text(x + 17, 142, s, 9, color, True)

    text(0, 142, "Correct top-five sets out of 100 streams", 10, INK, True)
    key(303, "Default", RUST)
    key(377, "Half reserve", TEAL)
    for p, name, x0 in [("mmlu", "MMLU", 0), ("hellaswag", "HellaSwag", 247)]:
        left = x0 + 22
        width = 182
        y0 = 25
        h = 87
        text(x0, 121, name, 10.8, INK, True)
        for y in (0, 25, 50, 75, 100):
            Y = y0 + h * y / 100
            rule(left, Y, left + width, Y)
            text(left - 6, Y - 3, str(y), 8, MUTE, right=True)
        for x in [0, 2, 4, 6, 8, 10]:
            X = left + width * x / 10
            rule(X, y0 - 2, X, y0)
            text(X - 2.3 if x != 10 else X - 4.5, y0 - 12, str(x), 8)
        for group, col in [("extended", TEAL), ("default", RUST)]:
            a = {
                int(r["seed"]): r
                for r in rows
                if r["panel"] == p and r["grid"] == group
            }
            if set(a) != set(range(2, 102)) or any(
                r["correct"] != r["returned"] for r in a.values()
            ):
                raise ValueError("unexpected replay")
            times = sorted(int(r["capped"]) for r in a.values() if int(r["correct"]))
            path = c.beginPath()
            path.moveTo(left, y0)
            height = y0
            for i, t in enumerate(times):
                x = left + width * t / 10**7
                path.lineTo(x, height)
                height = y0 + h * (i + 1) / 100
                path.lineTo(x, height)
            path.lineTo(left + width, height)
            c.setStrokeColor(HexColor(col))
            c.setLineWidth(1.95)
            c.drawPath(path)
            c.setFillColor(HexColor(col))
            c.circle(left + width, height, 2.25, stroke=0, fill=1)
            text(left + width + 6, height - 3.4, str(len(times)), 10, col, True)
    text(171, 0.9, "Questions sampled (millions)", 9, MUTE)
    c.showPage()
    c.save()


def main():
    dest = BASE / "output/pdf"
    dest.mkdir(parents=True, exist_ok=True)
    scratch = BASE / "tmp/pdfs"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        tmp = Path(tmp)
        graphic(tmp / "returns.pdf")
        copyfile(BASE / "near-ties.tex", tmp / "near-ties.tex")
        env = {
            **os.environ,
            "SOURCE_DATE_EPOCH": "1797768000",
            "FORCE_SOURCE_DATE": "1",
        }
        for _ in range(2):
            build = subprocess.run(
                [
                    "pdflatex",
                    "-no-shell-escape",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "near-ties.tex",
                ],
                cwd=tmp,
                env=env,
                capture_output=True,
            )
            if build.returncode != 0:
                raise RuntimeError(build.stdout.decode(errors="replace")[-1000:])
        warnings = [
            s
            for s in (tmp / "near-ties.log").read_text(errors="replace").splitlines()
            if "Overfull" in s or "Warning:" in s
        ]
        doc = PdfReader(tmp / "near-ties.pdf")
        print(len(doc.pages), "pages", len(doc.outline), "bookmarks", warnings[:6])
        for i, page in enumerate(doc.pages):
            print(i + 1, len(page.extract_text()), len(page.get("/Annots", [])))
        copyfile(tmp / "near-ties.pdf", dest / "near-ties.pdf")


if __name__ == "__main__":
    main()
