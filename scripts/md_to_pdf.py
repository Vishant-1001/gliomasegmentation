"""Minimal Markdown (headings, paragraphs, bullets, pipe tables) to PDF with reportlab.

Usage: python scripts/md_to_pdf.py report.md report.pdf
"""
import re, sys
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

src, dst = sys.argv[1], sys.argv[2]
ss = getSampleStyleSheet()
body = ss["BodyText"]; body.fontSize = 9.5; body.leading = 12.5
cell = ss["BodyText"].clone("cell"); cell.fontSize = 7.5; cell.leading = 9


def inline(t):
    t = escape(t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", t)
    return t


flow, para, bullets, table = [], [], [], []


def flush():
    global para, bullets, table
    if para:
        flow.append(Paragraph(inline(" ".join(para)), body)); para = []
    if bullets:
        flow.append(ListFlowable([ListItem(Paragraph(inline(b), body)) for b in bullets], bulletType="bullet"))
        bullets = []
    if table:
        rows = [[Paragraph(inline(c.strip()), cell) for c in r.strip().strip("|").split("|")] for r in table
                if not re.match(r"^\|?\s*:?-", r.strip())]
        t = Table(rows, repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        flow.append(t); table = []
    flow.append(Spacer(1, 4))


for line in open(src, encoding="utf-8").read().splitlines():
    s = line.rstrip()
    if s.startswith("|"):
        if para or bullets:
            flush()
        table.append(s); continue
    if table:
        flush()
    if not s:
        flush(); continue
    m = re.match(r"^(#{1,3})\s+(.*)", s)
    if m:
        flush()
        flow.append(Paragraph(inline(m.group(2)), ss[{1: "Title", 2: "Heading2", 3: "Heading3"}[len(m.group(1))]]))
        continue
    if re.match(r"^\s*[-*]\s+", s):
        if para:
            flush()
        bullets.append(re.sub(r"^\s*[-*]\s+", "", s)); continue
    para.append(s.strip())
flush()
SimpleDocTemplate(dst, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                  topMargin=1.6 * cm, bottomMargin=1.6 * cm).build(flow)
print("wrote", dst)
