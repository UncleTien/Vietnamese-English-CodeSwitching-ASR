#!/usr/bin/env python3
"""Regenerate the SVG charts from the included aggregate measurements."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

FIGURES = Path(__file__).resolve().parent
DARK = "#172636"
MUTED = "#43576a"
GRID = "#d8e3e8"
BLUE = "#285981"
TEAL = "#137665"
SLATE = "#60778d"
MARGIN = "#986014"
WIDTH = 850
LEFT = 231
RIGHT = 744


class Chart:
    def __init__(self, title, subtitle, height):
        self.elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
            'role="img" aria-labelledby="heading detail">',
            f'<title id="heading">{escape(title)}</title>',
            f'<desc id="detail">{escape(subtitle)}</desc>',
            f'<rect width="{WIDTH}" height="{height}" fill="#ffffff" rx="16"/>',
            '<g font-family="system-ui, -apple-system, sans-serif" fill="#172636">',
        ]
        self.text(27, 37, title, size=24, bold=True)
        self.text(27, 64, subtitle, color=MUTED)

    def text(self, x, y, value, *, size=15, color=DARK, bold=False, anchor="start"):
        weight = ' font-weight="650"' if bold else ""
        self.elements.append(
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
            f'font-size="{size}" fill="{color}"{weight}>{escape(str(value))}</text>'
        )

    def line(self, x1, y1, x2, y2, color=GRID, *, width=1, dashed=False):
        dash = ' stroke-dasharray="5 5"' if dashed else ""
        self.elements.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}"{dash}/>'
        )

    def bar(self, x, y, width, height, color):
        self.elements.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" '
            f'height="{height:.2f}" rx="2" fill="{color}"/>'
        )

    def dot(self, x, y, color):
        self.elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="{color}"/>')

    def save(self, name):
        (FIGURES / name).write_text("\n".join([*self.elements, "</g>", "</svg>", ""]))


def axis(chart, ticks, top, bottom, caption, scale):
    for tick in ticks:
        x = scale(tick)
        chart.line(x, top, x, bottom)
        chart.text(x, bottom + 23, f"{tick:g}", anchor="middle", color=MUTED)
    chart.text((LEFT + RIGHT) / 2, bottom + 48, caption, anchor="middle", color=MUTED)


def bars(name, title, subtitle, rows, fields, max_value, ticks, caption, format_value):
    row_height = 37 if len(fields) == 1 else 45
    bottom = 93 + len(rows) * row_height
    chart = Chart(title, subtitle, bottom + 67)

    def scale(value):
        return LEFT + (RIGHT - LEFT) * value / max_value

    axis(chart, ticks, 95, bottom, caption, scale)
    for index, (label, values) in enumerate(rows):
        y = 116 + index * row_height
        chart.text(27, y + 5, label, bold=label == "E3")
        for series, (value, color) in enumerate(zip(values, fields)):
            top = y - 9 if len(values) == 1 else y - 15 + series * 18
            bar_color = TEAL if label == "E3" and len(values) == 1 else color
            chart.bar(LEFT, top, scale(value) - LEFT, 13, bar_color)
            chart.text(scale(value) + 7, top + 11, format_value(value), size=13)
    chart.save(name)


def retention(data):
    rows = data["comparisons"]
    bottom = 102 + len(rows) * 44
    chart = Chart(
        "Vietnamese recognition after adaptation",
        "Held-out FLEURS Vietnamese test · paired change from A0 with 95% intervals",
        bottom + 68,
    )

    def scale(value):
        return LEFT + (RIGHT - LEFT) * (0.2 + value) / 1.4

    axis(chart, [-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2], 101, bottom,
         "Difference in WER (percentage points)", scale)
    margin = scale(data["non_inferiority_margin_pp"])
    chart.line(margin, 101, margin, bottom, MARGIN, width=2, dashed=True)
    chart.text(margin + 6, 92, "Margin +0.50", size=13, color=MARGIN)
    for index, row in enumerate(rows):
        y = 125 + index * 44
        label = row["configuration"]
        estimate = row["fleurs_test_wer_delta_pp"]
        low, high = row["paired_ci95_pp"]
        color = TEAL if label == "E3" else BLUE
        chart.text(27, y + 4, label, bold=label == "E3")
        chart.line(scale(low), y, scale(high), y, color, width=2)
        for endpoint in [low, high]:
            chart.line(scale(endpoint), y - 5, scale(endpoint), y + 5, color, width=2)
        chart.dot(scale(estimate), y, color)
        chart.text(scale(high) + 10, y + 4, f"{estimate:+.2f}", size=13, color=color)
    chart.save("vietnamese-retention.svg")


def main():
    data = json.loads((FIGURES / "aggregate_metrics.json").read_text())
    held_out = data["held_out"]
    percent = "{:.2f}".format
    bars("keyword-recall.svg", "English keyword recognition",
         "Held-out CodeSwitch_OM · 4,349 eligible labeled occurrences",
         [(r["configuration"], [r["strict_recall_percent"]]) for r in held_out],
         [BLUE], 50, [0, 10, 20, 30, 40, 50], "Strict keyword recall (%)", percent)
    bars("wer-cer.svg", "Word and character error rates",
         "Held-out CodeSwitch_OM · WER (upper bar) and CER (lower bar)",
         [(r["configuration"], [r["wer_percent"], r["cer_percent"]]) for r in held_out],
         [BLUE, SLATE], 16, [0, 4, 8, 12, 16], "Error rate (%)", percent)
    bars("fine-tuning-strategies.svg", "Development recall by strategy",
         "CodeSwitch_OM validation · four-epoch G3 comparisons and G4-selected E3",
         [(r["configuration"], [r["strict_recall_percent"]]) for r in data["development"]],
         [BLUE], 70, [0, 10, 20, 30, 40, 50, 60, 70],
         "Strict keyword recall (%)", percent)
    frequency = data["corpus_keyword_type_frequency"]
    counts = []
    for row in frequency:
        first, last = row["occurrences_min"], row["occurrences_max"]
        label = str(first) if first == last else f"{first}–{last}"
        counts.append((label, [row["types"]]))
    bars("keyword-frequency.svg", "Keyword type frequency",
         "Pinned CodeSwitch_OM inventory · each row groups types by labeled occurrences",
         counts, [BLUE], 900, [0, 150, 300, 450, 600, 750, 900],
         "Number of keyword types", str)
    retention(data["fleurs_test_retention"])


if __name__ == "__main__":
    main()
