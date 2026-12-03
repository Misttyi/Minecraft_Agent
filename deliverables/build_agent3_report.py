import argparse
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, PolyLine, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

root = Path(__file__).resolve().parents[1]
target = root / "deliverables"
parser = argparse.ArgumentParser(description="Render the v3 or v4 Agent 3 report source.")
parser.add_argument("--v4", action="store_true")
report_name = "report_agent3_rework_v4" if parser.parse_args().v4 else "report_agent3_rework"
font_file = Path("C:/Windows/Fonts/simhei.ttf")
FONT = "SimHei" if font_file.is_file() else "STSong-Light"
if font_file.is_file():
    pdfmetrics.registerFont(TTFont(FONT, str(font_file)))
else:
    pdfmetrics.registerFont(UnicodeCIDFont(FONT))
navy = colors.HexColor("#182a3d")
muted = colors.HexColor("#4f6474")
teal = colors.HexColor("#087873")
rule = colors.HexColor("#d8e2e8")
styles = {}
for name, size, leading, color, after in [
        ("body", 10.2, 15.8, navy, 6), ("title", 27, 33, navy, 3),
        ("sub", 13, 20, teal, 14), ("head", 14, 20, teal, 6),
        ("cell", 9, 13, navy, 0), ("caption", 8.5, 13, muted, 6)]:
    styles[name] = ParagraphStyle(name, fontName=FONT, fontSize=size, leading=leading,
                                  textColor=color, spaceAfter=after, wordWrap="CJK",
                                  allowWidows=0, allowOrphans=0)


def text(value, style="body"):
    return Paragraph(escape(value.replace("**", "")), styles[style])


def report_table(data):
    width = 475
    n = len(data[0])
    if n == 11:
        widths = [68] + [40.7] * 10
    elif n == 7:
        widths = [79, 45, 43, 45, 64, 75, 124]
    elif n == 3:
        widths = [110, 205, 160]
    elif n == 2:
        widths = [173, 302]
    else:
        widths = [width / n] * n
    result = Table([[text(x, "cell") for x in row] for row in data], colWidths=widths, hAlign="LEFT", repeatRows=1)
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3edf0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f9fa")]),
        ("LINEBELOW", (0, 0), (-1, 0), .5, rule),
        ("LINEBELOW", (0, -1), (-1, -1), .5, rule),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return result


def curves():
    history = json.loads((root / "runs/bc/rework_v3/dapg_repair/history.json").read_text(encoding="utf-8"))
    result = Drawing(475, 122)
    charts = [
        (0, "开发集选点分数", 1.0, [("selection_score", teal)]),
        (245, "验证动作一致率", 1.0, [("old", teal), ("v1", colors.HexColor("#ab582d"))]),
    ]
    for offset, title, ymax, keys in charts:
        left, right, low, high = offset + 25, offset + 225, 23, 93
        result.add(String(offset + 2, 108, title, fontName=FONT, fontSize=10, fillColor=navy))
        for frac in (0, .5, 1):
            y = low + frac * (high - low)
            result.add(Line(left, y, right, y, strokeColor=rule, strokeWidth=.7))
            result.add(String(left - 4, y - 3, f"{frac * ymax:g}", textAnchor="end",
                              fontName=FONT, fontSize=8, fillColor=muted))
        for idx, (key, color) in enumerate(keys):
            def metric(row):
                return (row["original_validation"]["accuracy"] if key == "old" else
                        row["repair_v1_validation"]["accuracy"] if key == "v1" else row[key])
            xy = [(left + row["epoch"] * (right - left) / 20,
                   low + metric(row) * (high - low) / ymax) for row in history]
            result.add(PolyLine(xy, strokeColor=color, strokeWidth=1.8))
            if len(keys) > 1:
                result.add(String(left + 6 + idx * 75, 2, ("原留出块", "v1验证")[idx],
                                  fontName=FONT, fontSize=8.5, fillColor=color))
        for ep in (0, 5, 10, 15, 20):
            x = left + ep * (right - left) / 20
            result.add(String(x, 10, str(ep), textAnchor="middle", fontName=FONT, fontSize=8, fillColor=muted))
    result.hAlign = "LEFT"
    return result


def decorate(canvas, doc):
    w, h = A4
    canvas.setFillColor(teal)
    canvas.rect(53, h - 29, 26, 3, fill=1, stroke=0)
    canvas.setFillColor(muted)
    canvas.setFont(FONT, 8)
    canvas.drawString(86, h - 30, "AI3603   人工智能理论及应用")
    canvas.setStrokeColor(rule)
    canvas.line(53, 31, w - 53, 31)
    canvas.drawString(53, 20, "Minecraft 生存   |   3号返工阶段报告")
    canvas.drawRightString(w - 53, 20, str(doc.page))


story, rows = [], []
for raw in ((target / f"{report_name}.md").read_text(encoding="utf-8") + "\n").splitlines():
    line = raw.strip()
    if line.startswith("|"):
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not all(re.fullmatch("[-:]+", c) for c in cells):
            rows.append(cells)
        continue
    if rows:
        story += [report_table(rows), Spacer(1, 9)]
        rows = []
    if line.startswith("# "):
        story.append(text(line[2:], "title"))
    elif line.startswith("路线 3 ·"):
        story.append(text(line, "sub"))
    elif line.startswith("## "):
        story.append(text(line[3:], "head"))
    elif line == "<!-- pagebreak -->":
        story.append(PageBreak())
    elif line == "<!-- bc-curve -->":
        story += [curves(), text("图 1  离线BC学习曲线。横轴为epoch；选点基于开发集，不基于v3。", "caption")]
    elif line.startswith("!["):
        label, relpath = re.fullmatch(r"!\[(.+)\]\((.+)\)", line).groups()
        picture = Image(str(target / relpath))
        scale = 470 / picture.imageWidth
        picture.drawWidth, picture.drawHeight = 470, scale * picture.imageHeight
        picture.hAlign = "LEFT"
        story += [picture, text(label + "，种子 1850，来自 2 号回放取帧。", "caption")]
    elif line:
        story.append(text(line))

doc = SimpleDocTemplate(str(target / f"{report_name}.pdf"), pagesize=A4, leftMargin=53, rightMargin=53,
                        topMargin=44, bottomMargin=41, title="Minecraft 生存智能体：3号返工阶段报告")
doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
