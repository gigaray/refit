"""Build the ReFIT class deck, draft v2: 12 content slides plus one backup slide.

Changes from v1 (user feedback 2026-11-30):
- footer: the master's "Classified as Microsoft Confidential" text box now reads
  "AI Accelerator Design · Fall 2026"; slide numbers on every slide after the title;
- new slide 3, RNN vs. reservoir computing (about 25% / 75%);
- v1 slides 5 and 6 merged into one results slide (inference table + training table);
- equations as LaTeX placeholder boxes (dashed, Consolas). Paste each into PowerPoint with
  Insert > Equation > LaTeX; the same LaTeX is in the speaker notes;
- the Beta channel chart moved to a backup slide (slide 14, Alpha vs. Beta settings).

Reads the team deck (default: f26-AIAD-ReFIT-slides.pptx next to this script) as the template,
keeps its title slide, theme and layouts, removes its other slides, and adds the slides below on the
"Title Only" layout. All colors are theme colors, so changing the theme restyles the deck.
Slide functions are named by their slide number in PowerPoint (the title slide is 1).

Writes a NEW file (default: f26-AIAD-ReFIT-slides-v2.pptx); the source deck is never changed.
Refuses to overwrite the output unless --force is given.

Usage (from the repo root):
    python report/slides/make_deck_v2.py
    python report/slides/make_deck_v2.py --force          # rebuild after edits
Needs python-pptx.
"""
import argparse
import copy
import os
import sys

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.dml import MSO_THEME_COLOR as TC
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
TITLE_SIZE = 26
WHITE = TC.BACKGROUND_1
CENTER = PP_ALIGN.CENTER
FOOTER_OLD = "Classified as Microsoft Confidential"
FOOTER_NEW = "AI Accelerator Design · Fall 2026"

# LaTeX for the equation boxes and the speaker notes. Basic commands only (no \text, \textstyle,
# \underbrace), to give PowerPoint's LaTeX input the best chance. |W| = number of entries in W.
EQ = {
    "rnn": r"h_t = \tanh(W_x u_t + W_{rec} h_{t-1} + b)",
    "bptt": r"\frac{\partial L}{\partial W_{rec}} = \sum_{t=1}^{128} \delta_t h_{t-1}^T, \quad "
            r"\delta_t = (W_{rec}^T \delta_{t+1}) \odot (1 - h_t^2)",
    "rnn_n": r"|W_x| + |W_{rec}| + |b| + |W_{out}| + |b_{out}| = 384 + 4096 + 64 + 384 + 6 = 4934",
    "esn": r"x_t = (1-a) x_{t-1} + a \tanh(W_{in} u_t + W_{res} x_{t-1} + b_{res})",
    "wres": r"W_{res} = \rho \frac{W_0}{\max_i |\mu_i(W_0)|}, \quad W_0 \sim U(-1,1)^{64 \times 64}",
    "ridge": r"W_{out} = Y X^T (X X^T + \lambda I)^{-1}, \quad |W_{out}| + |b_{out}| = 384 + 6 = 390",
    "shift": r"x_t = x_{t-1} + 2^{-k} (\tilde{x}_t - x_{t-1}) = x_{t-1} + "
             r"((\tilde{x}_t - x_{t-1}) \gg k)",
}


# ---------------------------------------------------------------- helpers

def title(s, text):
    t = s.shapes.title
    t.text = text
    for p in t.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(TITLE_SIZE)


def notes(s, text):
    s.notes_slide.notes_text_frame.text = text


def eq_notes(keys):
    return "\n".join(f"{k}: {EQ[k]}" for k in keys)


def _bullet(p):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.28)))
    pPr.set("indent", str(-Inches(0.28)))
    bu = OxmlElement("a:buChar")
    bu.set("char", "•")
    pPr.append(bu)


def _runs(p, para, size, color, bold):
    runs = para if isinstance(para, list) else [(para, {})]
    for text, opt in runs:
        r = p.add_run()
        r.text = text
        f = r.font
        f.size = Pt(opt.get("size", size))
        f.bold = opt.get("bold", bold)
        c = opt.get("color", color)
        if c is not None:
            f.color.theme_color = c


def tx(s, x, y, w, h, paras, size=16, color=None, bold=False, align=PP_ALIGN.LEFT,
       anchor=MSO_ANCHOR.TOP, bullets=False, space_after=6):
    """Text box. paras: list of str, or of [(text, {size, bold, color}), ...] runs."""
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        _runs(p, para, size, color, bold)
        p.alignment = align
        p.space_after = Pt(space_after)
        if bullets:
            _bullet(p)
    return box


def card(s, x, y, w, h, text="", fill=TC.BACKGROUND_2, fg=TC.TEXT_1, size=14, head=False,
         shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE):
    """Filled shape with text; lines split on \\n; head=True makes the first line bold."""
    sp = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sp.adjustments[0] = 0.12
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid()
        sp.fill.fore_color.theme_color = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.theme_color = line
        sp.line.width = Pt(1.25)
    sp.shadow.inherit = False
    tf = sp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.06))
    if text:
        for i, line_text in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            _runs(p, line_text, size, fg, head and i == 0)
            p.alignment = align
    return sp


def badge(s, x, y, label):
    """'Q…' badges are teal (a question we set out to answer); 'FOUND' is orange."""
    found = label.upper() == "FOUND"
    w = 0.85 if found else 0.5
    return card(s, x, y, w, 0.3, label.upper(), fill=TC.ACCENT_1 if found else TC.ACCENT_2,
                fg=WHITE, size=11, head=True)


def line(s, x1, y1, x2, y2, color=TC.ACCENT_3, width=1.0):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                               Inches(x2), Inches(y2))
    c.line.color.theme_color = color
    c.line.width = Pt(width)
    return c


def arrow(s, x1, y1, x2, y2, color=TC.ACCENT_4, width=2.0, dashed=False):
    c = line(s, x1, y1, x2, y2, color, width)
    if dashed:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    tail = OxmlElement("a:tailEnd")
    tail.set("type", "triangle")
    c.line._get_or_add_ln().append(tail)
    return c


def latex(s, x, y, w, h, key, label, size=10):
    """Dashed box holding LaTeX source, to be replaced by a PowerPoint equation."""
    sp = card(s, x, y, w, h, fill=WHITE, line=TC.ACCENT_4, shape=MSO_SHAPE.RECTANGLE,
              align=PP_ALIGN.LEFT)
    sp.line.width = Pt(1)
    sp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    tf = sp.text_frame
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.05))
    p0 = tf.paragraphs[0]
    _runs(p0, [(f"LaTeX · {label}", {"size": 9, "color": TC.ACCENT_4})], 9, None, False)
    p0.alignment = PP_ALIGN.LEFT
    p1 = tf.add_paragraph()
    r = p1.add_run()
    r.text = EQ[key]
    r.font.size = Pt(size)
    r.font.name = "Consolas"
    r.font.color.theme_color = TC.TEXT_1
    p1.alignment = PP_ALIGN.LEFT
    sp._element.find(qn("p:nvSpPr")).find(qn("p:cNvPr")).set("name", f"LaTeX {key}")
    return sp


def chart(s, x, y, w, h, categories, series, kind=XL_CHART_TYPE.COLUMN_CLUSTERED,
          colors=(TC.ACCENT_2, TC.ACCENT_3, TC.ACCENT_4), fmt="0.000", chart_title=None,
          log=False, vmin=None, vmax=None, label_size=11):
    cd = CategoryChartData()
    cd.categories = categories
    for name, vals in series:
        cd.add_series(name, vals)
    ch = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.font.size = Pt(12)
    ch.has_title = bool(chart_title)
    if chart_title:
        ch.chart_title.text_frame.text = chart_title
        for p in ch.chart_title.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(14)
                r.font.bold = True
    ch.has_legend = len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
    plot = ch.plots[0]
    plot.vary_by_categories = False
    plot.gap_width = 60
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.font.size = Pt(label_size)
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for ser, col in zip(plot.series, colors):
        ser.format.fill.solid()
        ser.format.fill.fore_color.theme_color = col
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.theme_color = TC.ACCENT_5
    va.major_gridlines.format.line.color.brightness = 0.6
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.number_format = fmt
    va.tick_labels.number_format_is_linked = False
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    if log:
        scaling = va._element.find(qn("c:scaling"))
        lb = OxmlElement("c:logBase")
        lb.set("val", "10")
        scaling.insert(0, lb)
    ch.category_axis.tick_labels.font.size = Pt(12)
    return ch


def table(s, x, y, w, h, rows, widths, size=12):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                           Inches(h)).table
    for i, cw in enumerate(widths):
        t.columns[i].width = Inches(cw)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.text = str(val)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
                for run in p.runs:
                    run.font.size = Pt(size)
                    run.font.bold = r == 0
    return t


# ---------------------------------------------------------------- template fixes

def set_footer(prs):
    """Replace the marking text on the master (and anywhere else it appears). Returns a count."""
    parts = []
    for m in prs.slide_masters:
        parts.append(m)
        parts.extend(m.slide_layouts)
    parts.extend(prs.slides)
    n = 0
    for part in parts:
        for sp in part.shapes:
            if not (sp.has_text_frame and FOOTER_OLD in sp.text_frame.text):
                continue
            runs = [r for p in sp.text_frame.paragraphs for r in p.runs]
            runs[0].text = FOOTER_NEW
            for r in runs[1:]:
                r.text = ""
            # drop the classification-marking tag, so it is an ordinary text box
            nvPr = sp._element.find(qn("p:nvSpPr")).find(qn("p:nvPr"))
            if nvPr is not None:
                for ext in nvPr.findall(qn("p:extLst")):
                    nvPr.remove(ext)
            sp.width = Inches(3.0)
            n += 1
    return n


def add_slide_number(s, n):
    """Copy the layout's slide-number placeholder (with its slidenum field) onto the slide."""
    src = next((ph for ph in s.slide_layout.placeholders
                if ph.placeholder_format.type == PP_PLACEHOLDER.SLIDE_NUMBER), None)
    if src is None:
        return False
    el = copy.deepcopy(src._element)
    cNvPr = el.find(qn("p:nvSpPr")).find(qn("p:cNvPr"))
    cNvPr.set("id", str(s.shapes._next_shape_id))
    for ext in cNvPr.findall(qn("a:extLst")):
        cNvPr.remove(ext)
    for t in el.iter(qn("a:t")):
        t.text = str(n)
    s.shapes._spTree.append(el)
    return True


# ---------------------------------------------------------------- slides

def s02(s):
    title(s, "Robots and wearables need recurrent inference on IMU streams, at the edge")
    tx(s, 0.5, 1.95, 5.7, 4.4, [
        "IMU streams (gait, terrain, activity) must be classified continuously, on the device",
        "Recurrent models fit streams, but an RNN learns every weight by backpropagation through "
        "time: minutes per model, many epochs, gradients that can vanish or explode",
        "Inference on embedded CPU cores costs time and energy",
        "Can an FPGA-accelerated reservoir do it at lower cost?",
    ], size=18, bullets=True, space_after=12)
    for x, label in zip((6.55, 8.7, 10.85),
                        ("IMU\n6 channels · 50 Hz", "Recurrent model\n64-unit state",
                         "Class\n6 activities")):
        card(s, x, 2.05, 1.85, 1.15, label, fill=TC.ACCENT_2, fg=WHITE, size=15, head=True)
    arrow(s, 8.42, 2.625, 8.68, 2.625)
    arrow(s, 10.57, 2.625, 10.83, 2.625)
    tx(s, 6.55, 3.6, 6.15, 0.4, ["Time budget per sample"], size=14, bold=True)
    card(s, 6.55, 4.05, 6.15, 0.55, fill=TC.BACKGROUND_2, line=TC.ACCENT_4,
         shape=MSO_SHAPE.RECTANGLE)
    tx(s, 6.65, 4.05, 5.95, 0.55, ["one sample every 20 ms"], size=14, align=PP_ALIGN.RIGHT,
       anchor=MSO_ANCHOR.MIDDLE)
    card(s, 6.55, 4.05, 0.06, 0.55, fill=TC.ACCENT_1, shape=MSO_SHAPE.RECTANGLE)
    arrow(s, 7.2, 4.95, 6.65, 4.62, color=TC.ACCENT_1, width=1.5)
    tx(s, 7.25, 4.75, 5.45, 1.3, [
        [("FPGA: 27,862 cycles × 10 ns = 279 µs", {"bold": True, "color": TC.ACCENT_1})],
        "per 128-sample window, so ≈ 2.2 µs per sample: about 0.01% of the 20 ms budget",
    ], size=14, space_after=2)
    notes(s, "Set the scene in robotics terms: onboard IMU perception. Don't promise "
             "'ultra-low energy'; the energy numbers come on slide 11.\n\n"
             "Costly to train: the RNN learns all 4,934 values by backpropagation through time. "
             "For the chosen configuration that is about 126 epochs (best epoch 86, then 40 of "
             "patience) of forward and backward passes over 6,056 windows of 128 steps: about "
             "1.4 trillion multiply-adds (estimate), ≈ 205 s on the laptop. The ESN fits 390 "
             "values in one pass: about 4 billion multiply-adds, ≈ 0.8 s.\n\n"
             "279 µs: 27,862 cycles per window (C/RTL co-simulation) × 10 ns at 100 MHz = "
             "278.6 µs; measured on the board 278.8–279.0 µs. Per step: 27,862 / 128 ≈ 218 "
             "cycles for 4,480 multiply-adds. Per sample: 279 / 128 ≈ 2.2 µs, against 20 ms "
             "between samples at 50 Hz.")


def s03(s):
    title(s, "Two ways to get a recurrent model: train every weight, or only the readout")
    # left, about 25%: vanilla RNN, unrolled over time
    card(s, 0.5, 1.85, 3.0, 4.6, fill=TC.BACKGROUND_2)
    tx(s, 0.65, 1.9, 2.0, 0.4, ["Vanilla RNN"], size=18, bold=True)
    tx(s, 0.65, 2.3, 1.9, 0.35, ["every weight trained"], size=12, color=TC.ACCENT_1)
    for x, h, u in zip((0.75, 1.7, 2.65), ("h1", "h2", "h128"), ("u1", "u2", "u128")):
        card(s, x, 3.2, 0.6, 0.5, h, fill=TC.ACCENT_4, fg=WHITE, size=12, head=True)
        card(s, x, 4.0, 0.6, 0.4, u, fill=WHITE, line=TC.ACCENT_4, size=11)
        arrow(s, x + 0.3, 3.98, x + 0.3, 3.72, color=TC.ACCENT_1, width=1.75)
    arrow(s, 1.37, 3.45, 1.68, 3.45, color=TC.ACCENT_1, width=1.75)
    arrow(s, 2.32, 3.45, 2.63, 3.45, color=TC.ACCENT_1, width=1.75)
    tx(s, 2.27, 3.02, 0.4, 0.3, ["…"], size=12, align=CENTER)
    card(s, 2.65, 2.45, 0.6, 0.42, "y", fill=WHITE, line=TC.ACCENT_4, size=12)
    arrow(s, 2.95, 3.18, 2.95, 2.89, color=TC.ACCENT_1, width=1.75)
    arrow(s, 3.25, 4.62, 0.75, 4.62, color=TC.ACCENT_6, width=1.5, dashed=True)
    tx(s, 0.65, 4.72, 2.75, 0.8, ["BPTT: gradients flow back through all 128 steps, for many "
                                  "epochs"], size=11)
    tx(s, 0.65, 5.55, 2.75, 0.85, ["4,934 values trained", "≈ 205 s per model"], size=13,
       bold=True, space_after=2)
    # right, about 75%: echo state network
    card(s, 3.7, 1.85, 9.1, 4.6, fill=TC.BACKGROUND_2)
    tx(s, 3.85, 1.9, 6.5, 0.4, ["Reservoir computing: echo state network (ESN)"], size=18,
       bold=True)
    tx(s, 3.85, 2.3, 1.9, 0.35, ["only the readout is trained"], size=12, color=TC.ACCENT_1)
    cx, cy = 7.55, 3.9
    card(s, 3.95, cy - 0.4, 1.2, 0.8, "u(t)\n6 channels", fill=WHITE, line=TC.ACCENT_4, size=12,
         head=True)
    arrow(s, 5.17, cy, 5.73, cy, color=TC.ACCENT_3)
    tx(s, 5.12, cy - 0.37, 0.65, 0.3, ["W_in"], size=11, align=CENTER)
    card(s, cx - 1.8, cy - 1.25, 3.6, 2.5, fill=WHITE, line=TC.ACCENT_3, shape=MSO_SHAPE.OVAL)
    nodes = [(-1.25, 0.10), (-0.85, -0.55), (-0.75, 0.60), (-0.30, -0.10), (-0.15, -0.80),
             (0.05, 0.70), (0.40, 0.05), (0.55, -0.70), (0.85, 0.55), (1.20, -0.20),
             (-0.35, 0.35)]
    edges = [(0, 1), (0, 2), (1, 3), (2, 10), (10, 3), (3, 6), (4, 7), (1, 4), (5, 8), (6, 8),
             (6, 9), (7, 9), (5, 10), (3, 4), (6, 7), (2, 5), (8, 9), (0, 3)]
    for i, j in edges:
        (xi, yi), (xj, yj) = nodes[i], nodes[j]
        line(s, cx + xi, cy + yi, cx + xj, cy + yj, color=TC.ACCENT_3, width=1.0)
    for dx, dy in nodes:
        card(s, cx + dx - 0.13, cy + dy - 0.13, 0.26, 0.26, fill=TC.ACCENT_2,
             shape=MSO_SHAPE.OVAL)
    card(s, 9.0, 2.6, 0.4, 0.4, "a", fill=TC.ACCENT_6, fg=WHITE, size=13, head=True,
         shape=MSO_SHAPE.OVAL)
    tx(s, 9.45, 2.6, 3.2, 0.4, ["leak a: how slowly the state forgets"], size=11,
       anchor=MSO_ANCHOR.MIDDLE)
    tx(s, 5.05, 5.17, 5.0, 0.3, ["64 units · W_res random, scaled to spectral radius ρ, frozen"],
       size=11, align=CENTER)
    arrow(s, 9.37, cy, 9.98, cy, color=TC.ACCENT_1)
    tx(s, 9.38, cy - 0.37, 0.6, 0.3, ["x(T)"], size=11, align=CENTER)
    card(s, 10.0, cy - 0.45, 1.5, 0.9, "W_out readout\nTRAINED", fill=TC.ACCENT_1, fg=WHITE,
         size=12, head=True)
    arrow(s, 11.52, cy, 11.68, cy, color=TC.ACCENT_1)
    card(s, 11.7, cy - 0.35, 0.95, 0.7, "y\n6 classes", fill=WHITE, line=TC.ACCENT_4, size=11,
         head=True)
    for x, step in zip((3.95, 6.9, 9.85), (
            "1 · Draw W_in and W_res once, at random; never train them",
            "2 · Run each window through; keep the final state x(T)",
            "3 · Fit W_out in one step (ridge regression): 390 values, < 1 s")):
        card(s, x, 5.55, 2.8, 0.8, step, fill=WHITE, line=TC.ACCENT_4, size=12)
    tx(s, 0.5, 6.5, 12.3, 0.3, ["Orange = trained · teal and grey = fixed"], size=11,
       color=TC.TEXT_2)
    notes(s, "About a quarter of the time on the RNN (left): every weight is trained by "
             "backpropagation through time, through all 128 steps, for many epochs.\n\n"
             "Most of the time on reservoir computing (right): the reservoir is a random, fixed "
             "dynamical system. W_in and W_res are drawn once; W_res is scaled so its spectral "
             "radius is ρ. The leak a sets how slowly the state forgets. Only the linear readout "
             "is trained, in one step (ridge regression).\n\n"
             "The reservoir here is drawn with shapes; the esn-anatomy figure can replace it.")


def s04(s):
    title(s, "One big question, broken into five measurable ones")
    card(s, 0.5, 1.85, 12.3, 1.0, fill=TC.ACCENT_2)
    tx(s, 0.7, 1.85, 10.3, 1.0, [[
        ("The big question: ", {"bold": True}),
        ("is a leaky ESN on an FPGA a suitable alternative to a trained RNN for edge IMU "
         "inference?", {}),
    ]], size=19, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    tx(s, 11.0, 1.85, 1.7, 1.0, ["→ slide 13"], size=14, color=WHITE, bold=True,
       align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    qs = [
        ("Is UCI HAR a fair stand-in for robot IMU sensing?", "slide 6"),
        ("Accuracy and training cost: leaky ESN vs. vanilla RNN?", "slide 7"),
        ("What does the FPGA take, and does it cost accuracy?", "slides 8–9"),
        ("How much faster than the Arm core on the same board?", "slide 10"),
        ("How much less energy per inference?", "slide 11"),
    ]
    for i, (q, where) in enumerate(qs):
        x = 0.5 + i * 2.49
        arrow(s, x + 1.17, 2.87, x + 1.17, 3.13, color=TC.ACCENT_2, width=1.75)
        card(s, x, 3.15, 2.34, 2.55, fill=TC.BACKGROUND_2)
        badge(s, x + 0.12, 3.27, f"Q{i + 1}")
        tx(s, x + 0.1, 3.7, 2.14, 1.5, [q], size=16)
        tx(s, x + 0.1, 5.25, 2.14, 0.35, [f"→ {where}"], size=12, color=TC.ACCENT_2,
           align=PP_ALIGN.RIGHT)
    tx(s, 0.5, 5.95, 12.3, 0.7, [
        "Aim: compare and contrast, not prove that RC is better.",
        "Background [cite]: ESNs and RNNs are both universal approximators.",
    ], size=13, color=TC.TEXT_2, space_after=2)
    notes(s, "We split one big question into five we could measure; the big question gets its "
             "answer on slide 13. The aim is compare and contrast, not proving RC superior. "
             "Universal approximation is background, cited only.")


def _cell_panel(s, x0, name, statuses, count):
    y0 = 1.85
    card(s, x0, y0, 6.0, 2.3, fill=TC.BACKGROUND_2)
    tx(s, x0 + 0.2, y0 + 0.05, 3.2, 0.4, [name], size=18, bold=True)
    for bx, label in ((0.2, "Input\n6 ch"), (2.25, "State\n64 units"),
                      (4.3, "Readout\n6 classes")):
        card(s, x0 + bx, y0 + 0.5, 1.5, 0.7, label, fill=WHITE, line=TC.ACCENT_4, size=13,
             head=True)
    arrow(s, x0 + 1.72, y0 + 0.85, x0 + 2.23, y0 + 0.85)
    arrow(s, x0 + 3.77, y0 + 0.85, x0 + 4.28, y0 + 0.85)
    for px, (wname, trained) in zip((1.5, 2.525, 3.55), statuses):
        card(s, x0 + px, y0 + 1.3, 0.95, 0.5, f"{wname}\n{'TRAINED' if trained else 'FROZEN'}",
             fill=TC.ACCENT_1 if trained else TC.ACCENT_3, fg=WHITE, size=10, head=True)
    tx(s, x0 + 0.2, y0 + 1.85, 5.6, 0.4, [count], size=14, bold=True)


def s05(s):
    title(s, "A leaky ESN is an RNN whose recurrent weights are never trained")
    _cell_panel(s, 0.5, "Vanilla RNN", [("W_x", True), ("W_rec", True), ("W_out", True)],
                "4,934 values trained · backpropagation through time")
    _cell_panel(s, 6.8, "Leaky ESN", [("W_in", False), ("W_res", False), ("W_out", True)],
                "390 values trained · ridge regression, closed form")
    card(s, 6.8 + 3.45, 1.9, 0.38, 0.38, "a", fill=TC.ACCENT_6, fg=WHITE, size=13, head=True,
         shape=MSO_SHAPE.OVAL)
    tx(s, 6.8 + 3.88, 1.9, 2.0, 0.38, ["leak a = 1/32, 1/64"], size=12,
       anchor=MSO_ANCHOR.MIDDLE)
    for x, boxes in (
        (0.5, (("rnn", "RNN update"), ("bptt", "BPTT gradient (trains W_rec)"),
               ("rnn_n", "RNN: trained values"))),
        (6.8, (("esn", "ESN update"), ("wres", "W_res: drawn once, never trained"),
               ("ridge", "readout: ridge regression; X = final states + a row of 1s "
                         "(65 × 6,056)"))),
    ):
        for k, (key, label) in enumerate(boxes):
            latex(s, x, 4.3 + k * 0.67, 6.0, 0.62, key, label)
    tx(s, 0.5, 6.32, 12.3, 0.45, [
        "Same datapath, so the comparison isolates training. That is why the baseline is a "
        "vanilla RNN, not a GRU or LSTM."], size=13, color=TC.TEXT_2, align=CENTER)
    notes(s, "Key design choice: the same datapath, so the comparison isolates training. That "
             "is why we chose a vanilla RNN and not a GRU or LSTM. The leak is a fixed, scalar "
             "update gate.\n\n"
             "BPTT: the gradient for W_rec multiplies 128 Jacobians in a row, so it can vanish "
             "or explode; that is why training clips gradients. The ESN avoids it: W_res is "
             "drawn once and scaled to spectral radius ρ, and only the readout is fitted, in "
             "closed form.\n\n"
             "Inference uses all 4,934 values for both models; 390 is what the ESN trains.\n\n"
             "LaTeX (paste into Insert > Equation > LaTeX; |W| = number of entries):\n"
             + eq_notes(("rnn", "bptt", "rnn_n", "esn", "wres", "ridge")))


def s06(s):
    title(s, "UCI HAR, raw IMU: gravity is what separates the postures")
    tx(s, 0.5, 1.9, 5.5, 3.0, [
        "30 subjects, 6 activities, 50 Hz; 128-sample windows (2.56 s)",
        "Test: 2,947 windows from 9 subjects not seen in training",
        "Inputs: 6 raw channels, total_acc + body_gyro",
        "Normalized per channel with the training windows' mean and std; on the board, the Arm "
        "normalizes before the FPGA",
    ], size=16, bullets=True, space_after=10)
    badge(s, 0.5, 5.05, "FOUND")
    tx(s, 1.45, 4.98, 4.55, 1.2, [
        "Without gravity (body_acc), sitting, standing and lying merge into one class. "
        "It changed the team spec."], size=15)
    chart(s, 6.2, 1.85, 6.6, 3.9,
          ["body_acc + body_gyro (gravity removed)", "total_acc + body_gyro (gravity kept)"],
          [("Vanilla RNN, team spec", (0.671, 0.935)),
           ("Logistic regression, window mean/std", (0.660, 0.881))],
          colors=(TC.ACCENT_2, TC.ACCENT_3), fmt="0.000",
          chart_title="Validation accuracy, 1,296 windows (test set not used)", vmin=0, vmax=1)
    tx(s, 6.2, 5.8, 6.6, 0.4, [[("Static postures, RNN F1: 0.02–0.53 → 0.86–1.00",
                                 {"bold": True, "color": TC.ACCENT_1})]], size=15)
    tx(s, 6.2, 6.25, 6.6, 0.55, [
        "Source: team spec §1, channel check on fit → validation. Beta-script runs on the test "
        "set: backup slide 14."], size=11, color=TC.TEXT_2)
    notes(s, "It changed the team spec. Both models, the RNN and a simple logistic regression, "
             "gain the same way, so this is about the data, not the model. Limits, said once: "
             "classification of pre-segmented windows, a lab and a waist-mounted phone, not "
             "control.\n\n"
             "If asked about 9 channels: logistic regression with all 9 reaches 0.887, vs. "
             "0.881 with total_acc + body_gyro. body_acc is total_acc minus the filtered "
             "gravity, so it adds little.\n\n"
             "Normalization is the same rule for every model: z-score per channel, mean and "
             "std from the training windows only (artifacts/norm.json). The Arm host "
             "normalizes and converts to fixed point before sending data to the FPGA.")


def s07(s):
    title(s, "Results at a glance: the ESN trains ≈ 250× faster; the RNN is 4–7 points more "
             "accurate")
    tx(s, 0.5, 1.8, 12.3, 0.35, [[("Inference per window: latency · energy (whole board)",
                                   {"bold": True})]], size=14)
    table(s, 0.5, 2.15, 12.3, 1.7, [
        ["Model", "FPGA (fixed point)", "Arm A53 · C/C++", "Arm A53 · NumPy", "x86 PC · NumPy"],
        ["Vanilla RNN", "279 µs · 954 µJ", "3.19 ms · 10.6 mJ", "7.91 ms · 27.6 mJ",
         "299 µs · —"],
        ["Leaky ESN, a = 1/32", "279 µs · 954 µJ", "3.09 ms · 10.3 mJ", "14.6 ms · —",
         "456 µs · —"],
        ["Leaky ESN, a = 1/64", "279 µs · 956 µJ", "3.22 ms · 10.8 mJ", "14.6 ms · —",
         "459 µs · —"],
    ], widths=(2.7, 2.4, 2.4, 2.4, 2.4), size=14)
    tx(s, 0.5, 3.92, 12.3, 0.35, [
        "Accuracy is the same on all four platforms (all 2,947 test windows). FPGA: kernel "
        "time. Energy: INA260, whole SOM at 5 V. —: not measured."], size=11, color=TC.TEXT_2)
    tx(s, 0.5, 4.3, 8.4, 0.35, [[("Training", {"bold": True})]], size=14)
    table(s, 0.5, 4.65, 8.4, 1.7, [
        ["Model", "Test acc", "Macro-F1", "Trained values", "How", "Training time"],
        ["Vanilla RNN", "0.857", "0.855", "4,934", "BPTT, Adam", "≈ 205 s"],
        ["Leaky ESN, a = 1/32", "0.815", "0.812", "390", "ridge, closed form", "≈ 0.8 s"],
        ["Leaky ESN, a = 1/64", "0.791", "0.772", "390", "ridge, closed form", "≈ 0.8 s"],
    ], widths=(2.0, 0.95, 1.0, 1.25, 1.9, 1.3), size=13)
    tx(s, 0.5, 6.4, 8.4, 0.4, [
        "Training time on the same laptop: RNN per configuration; ESN per reservoir, all 11 λ "
        "values."], size=11, color=TC.TEXT_2)
    tx(s, 9.2, 4.3, 3.6, 0.75, ["≈ 250×"], size=40, bold=True, color=TC.ACCENT_1)
    tx(s, 9.2, 5.05, 3.6, 0.6, ["less training time; 12.7× fewer trained values"], size=13)
    badge(s, 9.2, 5.75, "FOUND")
    tx(s, 10.1, 5.65, 2.7, 1.15, [
        "RNN training is fragile: body-only channels gave 35–60% across machines, with the "
        "same code, seed and data"], size=11)
    notes(s, "Be honest: the RNN is more accurate on this task. The ESN's case is training: "
             "390 trained values instead of 4,934 (12.7× fewer), ≈ 0.8 s instead of ≈ 205 s "
             "(≈ 250×), closed form. At inference both models use all 4,934 values and cost "
             "the same on each platform.\n\n"
             "The latency and energy numbers are explained on slides 10 and 11.")


def s08(s):
    title(s, "On the FPGA, accuracy is unchanged: bit-exact on all 2,947 test windows")
    steps = [
        ("Float model\nNumPy / PyTorch", TC.BACKGROUND_2, TC.TEXT_1, ["reference"]),
        ("Fixed-point emulation\nPC, ap_fixed", TC.ACCENT_2, WHITE,
         ["✓ same class as float:", "100% · 99.97% · 99.93%"]),
        ("C sim + C/RTL co-sim\nVitis HLS", TC.ACCENT_2, WHITE,
         ["✓ bit-exact vs. emulation", "(64 golden windows)"]),
        ("KR260 board\nFPGA, 100 MHz", TC.ACCENT_1, WHITE,
         ["✓ bit-exact on 2,947 / 2,947", "accuracy unchanged"]),
    ]
    for i, (label, fill, fg, result) in enumerate(steps):
        x = 0.5 + i * 3.15
        card(s, x, 1.95, 2.85, 1.25, label, fill=fill, fg=fg, size=15, head=True)
        if i < 3:
            arrow(s, x + 2.87, 2.575, x + 3.13, 2.575)
        tx(s, x, 3.3, 2.85, 1.0, result, size=13, align=CENTER, space_after=2)
    table(s, 0.5, 4.45, 7.6, 1.75, [
        ["Test set, 2,947 windows", "Vanilla RNN", "ESN a = 1/32", "ESN a = 1/64"],
        ["Accuracy, float (PC)", "0.8571", "0.8154", "0.7910"],
        ["Accuracy, FPGA (board)", "0.8571", "0.8154", "0.7910"],
        ["Same class as float", "2,947", "2,946", "2,945"],
    ], widths=(3.1, 1.5, 1.5, 1.5), size=13)
    tx(s, 8.4, 4.45, 4.4, 1.85, [
        "Equal to 4 decimals, yet not a copy: ESN 1/32 changes 1 window (wrong either way); "
        "ESN 1/64 changes 2, one fixed and one broken",
        "No quantization-aware training was needed",
    ], size=13, bullets=True)
    tx(s, 0.5, 6.35, 12.2, 0.4, [
        "Fixed point: ap_fixed; tanh as a lookup table; readout weights ap_fixed<20,6>"],
       size=12, color=TC.TEXT_2)
    notes(s, "Same accuracy to four decimals is measured, not copied. ESN a = 1/32: the FPGA "
             "differs from float on window 1182, and both answers are wrong. ESN a = 1/64: the "
             "FPGA gets window 259 right that float got wrong, and window 2536 wrong that "
             "float got right, so the count of correct windows is the same. Macro-F1 agrees "
             "to three decimals. No quantization-aware training was needed.")


def s09(s):
    title(s, "One FPGA IP runs all three models in the same 27,862 cycles")
    row1 = [(0.5, 1.6, "Inputs\n128 × 6", TC.BACKGROUND_2, TC.TEXT_1),
            (2.4, 1.7, "MAC array\nDSP", TC.ACCENT_2, WHITE),
            (4.4, 1.7, "tanh\nlookup (BRAM)", TC.ACCENT_2, WHITE),
            (6.4, 1.7, "Leak\nshift (ESN)", TC.ACCENT_1, WHITE)]
    for x, w, label, fill, fg in row1:
        card(s, x, 1.95, w, 0.95, label, fill=fill, fg=fg, size=14, head=True)
    arrow(s, 2.12, 2.425, 2.38, 2.425)
    arrow(s, 4.12, 2.425, 4.38, 2.425)
    arrow(s, 6.12, 2.425, 6.38, 2.425)
    card(s, 2.4, 3.4, 5.7, 0.8, "State x · 64 units · 128 steps", fill=TC.ACCENT_4,
         fg=WHITE, size=14, head=True)
    arrow(s, 7.25, 2.92, 7.25, 3.38)
    arrow(s, 3.25, 3.38, 3.25, 2.92)
    card(s, 0.5, 3.4, 1.6, 0.8, "Weights\n4,934 constants\nin the IP", fill=TC.BACKGROUND_2,
         line=TC.ACCENT_4, size=11, head=True)
    card(s, 2.4, 4.6, 2.6, 0.8, "Readout\nW_out, b_out: 390 values", fill=TC.ACCENT_2, fg=WHITE,
         size=13, head=True)
    card(s, 5.5, 4.6, 2.6, 0.8, "6 logits\n+ class", fill=TC.BACKGROUND_2, size=14, head=True)
    arrow(s, 3.7, 4.22, 3.7, 4.58)
    arrow(s, 5.02, 5.0, 5.48, 5.0)
    latex(s, 0.5, 5.6, 7.6, 0.62, "shift", "leak as a shift: k = 5 for a = 1/32, k = 6 for "
                                           "a = 1/64; x̃ = tanh(…)")
    tx(s, 0.5, 6.28, 7.6, 0.55, [
        "Inference uses all 4,934 values for every model on every platform (FPGA: constants in "
        "the IP; Arm and PC: 19.7 KB of float32 in memory). 390 is only what the ESN trains."],
       size=11, color=TC.TEXT_2)
    table(s, 8.5, 1.95, 4.3, 2.75, [
        ["Post-implementation", "RNN", "ESN 1/32", "ESN 1/64"],
        ["LUT", "6,915", "6,923", "7,131"],
        ["FF", "8,436", "9,378", "9,359"],
        ["DSP", "79", "79", "79"],
        ["BRAM18", "2", "2", "2"],
        ["Cycles / window", "27,862", "27,862", "27,862"],
        ["Setup slack (ns)", "+3.68", "+2.65", "+3.35"],
    ], widths=(1.45, 0.95, 0.95, 0.95), size=12)
    badge(s, 8.5, 4.95, "FOUND")
    tx(s, 9.4, 4.85, 3.4, 0.75, [
        "An RNN is an ESN with a = 1 and trained weights: one IP serves both"], size=12)
    badge(s, 8.5, 5.75, "FOUND")
    tx(s, 9.4, 5.65, 3.4, 1.15, [
        "A leak a = 2^−k is a shift: same cycles, DSP and BRAM; +0.1–3% LUT, +11% FF"],
       size=12)
    notes(s, "An RNN is an ESN with a = 1 and trained weights, so one IP serves all three. "
             "The leak multiplies by a = 2^−k, which in fixed point is a right shift by k: "
             "wiring, no multiplier and no extra cycle. Same cycles, DSP and BRAM; the "
             "subtract-shift-add and its registers add 0.1–3% LUT and about 11% FF. "
             "The ESN's advantage is in training, not in the accelerator.\n\n"
             "Inference needs all 4,934 values for both models on every platform. On the "
             "FPGA they are compiled into the IP; on the Arm and the PC they are loaded into "
             "memory (19,736 bytes in float32). Only the number of trained values differs.\n\n"
             "LaTeX (paste into Insert > Equation > LaTeX):\n" + eq_notes(("shift",)))


def s10(s):
    title(s, "The FPGA is ≈ 11× faster than the Arm core next to it")
    # Bar charts list categories bottom-up: FPGA first puts it at the bottom.
    chart(s, 0.5, 1.9, 8.3, 4.55,
          ["FPGA (kernel)", "Arm A53 · C/C++", "Arm A53 · NumPy", "x86 PC · NumPy"],
          [("Vanilla RNN", (278.97, 3190.7, 7911, 298.6)),
           ("ESN a = 1/32", (278.83, 3087.2, 14646, 456.1)),
           ("ESN a = 1/64", (278.83, 3218.9, 14569, 458.5))],
          kind=XL_CHART_TYPE.BAR_CLUSTERED, colors=(TC.ACCENT_4, TC.ACCENT_2, TC.ACCENT_3),
          fmt="#,##0", chart_title="Latency per window, µs (log scale)", log=True, vmin=100,
          vmax=100000, label_size=10)
    tx(s, 9.1, 1.9, 3.7, 0.9, ["≈ 11×"], size=54, bold=True, color=TC.ACCENT_1)
    tx(s, 9.1, 2.85, 3.7, 0.8, [
        "FPGA vs. Arm C/C++ on the same chip: 279 µs vs. 3.1–3.2 ms"], size=15)
    tx(s, 9.1, 3.65, 3.7, 0.5, ["End to end, incl. data transfer: 284 µs"], size=13)
    badge(s, 9.1, 4.2, "FOUND")
    tx(s, 9.1, 4.55, 3.7, 1.9, [
        "NumPy makes the ESN look 1.5–1.9× slower; in C/C++ the two are within 4%",
        "The leak adds a few small vector operations per step, and each NumPy call has a fixed "
        "overhead: ≈ 1.2 µs per step on the PC, ≈ 53 µs on the A53",
        "Timed at batch 1 (one window, as on a device), not tuning",
    ], size=12, space_after=4)
    tx(s, 0.5, 6.5, 12.2, 0.35, [
        "Arm C/C++: g++ 13.3.0 -O3, 1 core, not hand-tuned (no NEON). x86 PC: Ryzen 7 "
        "9800X3D, 1 thread."], size=11, color=TC.TEXT_2)
    notes(s, "The Arm code is compiled -O3 on one core, not hand-tuned (no NEON); an optimized "
             "build would narrow the gap. Both models cost the same on each platform.\n\n"
             "Why NumPy is slow for the ESN: each step the ESN does the same matrix work as the "
             "RNN plus the leak blend, a few small NumPy operations on 64-element vectors. The "
             "arithmetic is tiny, but every NumPy call has a fixed dispatch cost: (456 − 299) / "
             "128 ≈ 1.2 µs per step on the PC, (14,646 − 7,911) / 128 ≈ 53 µs on the A53. "
             "These timings are inference at batch 1, as a device would run. Tuning runs "
             "batched over all windows, which spreads the overhead; that is why the ESN grid "
             "takes only ≈ 0.8 s per reservoir.")


def s11(s):
    title(s, "≈ 11× less energy per window, mostly by finishing sooner")
    cats = ["RNN", "ESN 1/32", "ESN 1/64"]
    chart(s, 0.5, 1.9, 4.1, 4.3, cats,
          [("Arm A53 C/C++", (10600, 10300, 10800)), ("FPGA", (954, 954, 956))],
          colors=(TC.ACCENT_4, TC.ACCENT_1), fmt="#,##0",
          chart_title="Whole board, µJ per window", vmin=0)
    chart(s, 4.7, 1.9, 4.1, 4.3, cats,
          [("Arm A53 C/C++", (494, 510, 531)), ("FPGA", (33, 33, 36))],
          colors=(TC.ACCENT_4, TC.ACCENT_1), fmt="#,##0",
          chart_title="Above idle, µJ per window", vmin=0)
    tx(s, 0.5, 6.25, 8.3, 0.45, [
        "FPGA uses ≈ 11× less (whole board) and ≈ 15× less (above idle); ESN = RNN on each "
        "platform"], size=14, bold=True)
    tx(s, 9.2, 1.9, 3.6, 0.6, ["Board power while one Arm core computes"], size=14,
       bold=True)
    # 2.9 in of bar = 3.34 W
    card(s, 9.4, 2.55, 1.2, 0.143, fill=TC.ACCENT_1, shape=MSO_SHAPE.RECTANGLE)
    card(s, 9.4, 2.693, 1.2, 2.757, fill=TC.BACKGROUND_2, line=TC.ACCENT_4,
         shape=MSO_SHAPE.RECTANGLE)
    tx(s, 10.75, 2.35, 2.1, 0.6, [[("+ ≈ 0.16 W computing",
                                    {"bold": True, "color": TC.ACCENT_1})]], size=13)
    tx(s, 10.75, 3.8, 2.1, 0.8, ["≈ 3.2 W idle"], size=15)
    badge(s, 9.2, 5.65, "FOUND")
    tx(s, 10.1, 5.55, 2.7, 0.9, ["Idle dominates, so energy follows latency"], size=13)
    notes(s, "Same board, same models, measured with the board's power monitor (INA260, whole "
             "SOM at 5 V). Per-window energy, not a system-level saving. ESN and RNN are equal "
             "here too. FPGA and Arm were measured on different days and setups (about 3% "
             "drift in whole-board values).")


def s12(s):
    title(s, "Contributions: what we know now")
    card(s, 0.5, 1.9, 6.0, 0.55, "Q · answered (known unknowns)", fill=TC.ACCENT_2,
         fg=WHITE, size=16, head=True)
    card(s, 6.8, 1.9, 6.0, 0.55, "FOUND · along the way (unknown unknowns)", fill=TC.ACCENT_1,
         fg=WHITE, size=16, head=True)
    left = [
        "ESN: 92–95% of the RNN's accuracy; 12.7× fewer trained values, ≈ 250× faster to "
        "train, closed form",
        "FPGA: accuracy unchanged, bit-exact on every test window",
        "FPGA vs. Arm, one board: ≈ 11× faster, ≈ 11× less energy (≈ 15× above idle)",
        "UCI HAR: suitable for IMU perception, with known limits",
    ]
    right = [
        "Gravity separates the static postures",
        "RNN training is fragile across CPUs",
        "One IP serves RNN and ESN; the leak is a shift (no extra cycles)",
        "NumPy timing misleads; idle power dominates energy",
    ]
    for i, (a, b) in enumerate(zip(left, right)):
        y = 2.55 + i * 0.85
        card(s, 0.5, y, 6.0, 0.75, a, size=14, align=PP_ALIGN.LEFT)
        card(s, 6.8, y, 6.0, 0.75, b, size=14, align=PP_ALIGN.LEFT)
    tx(s, 0.5, 6.0, 1.4, 0.45, ["Reusable:"], size=14, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    for x, w, label in ((1.9, 2.6, "FPGA IP for 3 models"), (4.6, 2.6, "C/C++ Arm baseline"),
                        (7.3, 3.0, "Golden-vector and test-set tools"),
                        (10.4, 2.4, "Data table")):
        card(s, x, 6.0, w, 0.45, label, fill=WHITE, line=TC.ACCENT_4, size=12)
    notes(s, "This is the slide to leave up during questions if there's no time to return to "
             "slide 13.")


def s13(s):
    title(s, "The ESN wins on training; on an FPGA it is a suitable alternative for IMU "
             "perception")
    for x, head, col, items in (
        (0.5, "✓  We claim", TC.ACCENT_2, [
            [("The ESN wins every training measure: ", {"bold": True}),
             ("12.7× fewer trained values (390 vs. 4,934), ≈ 250× less training time, closed "
              "form: no gradients, no epochs", {})],
            "Its inference cost equals the RNN's on every platform, at 4–7 points lower "
            "accuracy",
            "On the FPGA: ≈ 11× faster and ≈ 11× less energy per window than the Arm core on "
            "the same board"]),
        (6.8, "✗  We do not claim", TC.ACCENT_6, [
            "Control or prediction of robot dynamics: no robot data, no control task",
            "A system-level energy saving: these are per-window numbers on one board",
            "That the ESN beats a gated RNN (GRU / LSTM): not tested"]),
    ):
        card(s, x, 1.85, 6.0, 2.3, fill=TC.BACKGROUND_2)
        tx(s, x + 0.2, 1.9, 5.6, 0.4, [[(head, {"bold": True, "color": col})]], size=17)
        tx(s, x + 0.2, 2.32, 5.6, 1.8, items, size=13, bullets=True, space_after=5)
    # distance to real use
    card(s, 0.5, 4.3, 12.3, 2.55, fill=TC.BACKGROUND_2)
    tx(s, 0.7, 4.35, 5.0, 0.4, [[("Distance to real use", {"bold": True})]], size=16)
    tx(s, 0.7, 4.73, 5.0, 0.35, ["Closeness of the pipeline to production (qualitative)"],
       size=12, color=TC.TEXT_2)
    for i, lvl in enumerate(("Low", "Moderate", "High", "Very high")):
        on = lvl in ("Moderate", "High")
        card(s, 0.7 + i * 1.22, 5.15, 1.17, 0.48, lvl, fill=TC.ACCENT_2 if on else WHITE,
             fg=WHITE if on else TC.TEXT_2, line=None if on else TC.ACCENT_4, size=12,
             head=on, shape=MSO_SHAPE.RECTANGLE)
    card(s, 1.92, 5.7, 2.39, 0.06, fill=TC.ACCENT_1, shape=MSO_SHAPE.RECTANGLE)
    tx(s, 1.92, 5.8, 2.39, 0.38, [[("Moderate to High", {"bold": True,
                                                         "color": TC.ACCENT_1})]],
       size=14, align=CENTER)
    tx(s, 0.7, 6.25, 5.0, 0.55, [
        "v1.1 (this project): seed spread on test · sparse reservoir · CPU throughput and "
        "memory"], size=10, color=TC.TEXT_2)
    tx(s, 5.85, 4.4, 6.8, 2.4, [
        [("Why High: ", {"bold": True}),
         ("every step is standard practice: ridge regression, BPTT, fixed-point arithmetic, "
          "Vitis HLS. The K26 is a production module; the KR260 is its starter kit", {})],
        [("Why not Very high: ", {"bold": True}),
         ("UCI HAR is lab data: a phone at the waist, 30 people, windows cut in advance", {})],
        [("Next step: real robot data", {"bold": True, "color": TC.ACCENT_1, "size": 15})],
        [("Then: ", {"bold": True}),
         ("continuous streams · on-device readout retraining · idle power management · other "
          "users and sensors · a gated RNN on the FPGA", {})],
    ], size=12, space_after=5)
    notes(s, "End on the big question from slide 4: a suitable alternative, yes, for "
             "perception; a replacement, not shown.\n\n"
             "Careful with the wording: inference uses all 4,934 values for both models; 390 "
             "is what the ESN trains.\n\n"
             "Distance to real use is a qualitative rating of the pipeline (methods and "
             "toolchain), not of the accuracy. Nothing in it is exotic, so the next step is "
             "real robot data.")


def s14(s):
    title(s, "Backup: Alpha vs. Beta RNN settings")
    table(s, 0.5, 1.85, 7.9, 4.4, [
        ["Setting", "Alpha (python/rnn.py, team spec)", "Beta (v1.3 reference script)"],
        ["Channels", "total_acc + body_gyro",
         "Beta1: body_acc + body_gyro · Beta2: all 9 · Beta3: total_acc + body_gyro"],
        ["Train / validation subjects", "17 / 4 (val 3, 5, 6, 15)",
         "16 / 5 (val 1, 3, 15, 25, 27)"],
        ["Normalization", "Per channel, mean and std of the training windows", "Same rule"],
        ["Hyperparameters", "Best of 8 on validation: lr 1e-3, weight decay 0, clip 1",
         "Fixed: Adam, lr 1e-3, batch 64, clip 1"],
        ["Max epochs / patience", "300 / 40", "30 / 5"],
        ["Early stop on", "Validation accuracy", "Validation loss"],
        ["Seed", "0", "42"],
        ["Test accuracy", "0.857", "Chart →"],
    ], widths=(1.9, 2.9, 3.1), size=11)
    # Bar charts list categories bottom-up: reversed so Beta1 is on top.
    ch = chart(s, 8.6, 1.85, 4.2, 3.9,
               ["Beta3-A: Beta3 + Alpha's settings", "Beta3: total_acc + body_gyro",
                "Beta2: all 9 channels", "Beta1: body_acc + body_gyro"],
               [("Test accuracy (%)", (86.46, 76.76, 73.67, 36.48))],
               kind=XL_CHART_TYPE.BAR_CLUSTERED, colors=(TC.ACCENT_4,), fmt='0.0"%"',
               chart_title="Test accuracy, Colab Intel Broadwell", vmin=0, vmax=100,
               label_size=10)
    pt = ch.plots[0].series[0].points[0]
    pt.format.fill.solid()
    pt.format.fill.fore_color.theme_color = TC.ACCENT_1
    tx(s, 8.6, 5.8, 4.2, 0.75, [
        "Same channels, same machine type: Beta3 → Beta3-A gains ≈ 10 points. The settings, "
        "not the channels, separate Alpha from Beta."], size=12, bold=True)
    tx(s, 0.5, 6.35, 7.9, 0.5, [
        "Beta3-A: the v1.3 script with Alpha's channels, split, seed 0, 300 epochs and patience "
        "40 (86.87% on the laptop). Sources: team spec §1; report/OnRequest-refit-data-"
        "collected.md."], size=10, color=TC.TEXT_2)
    notes(s, "Backup, for questions about the earlier RNN runs. Normalization is the same rule "
             "for Alpha and Beta, so it does not explain the gap. The settings that differ are "
             "the split, the seed, tuning, the epoch budget and the early-stop metric; Beta3-A "
             "changed them together, so they can't be separated.\n\n"
             "Why 6 channels beat 9 in the Beta runs: single runs on one machine type, and on "
             "an AMD EPYC machine 9 channels reached 84.56%. Not a ranking. The robust finding "
             "is only that gravity is needed.")


SLIDES = [s02, s03, s04, s05, s06, s07, s08, s09, s10, s11, s12, s13, s14]


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=os.path.join(HERE, "f26-AIAD-ReFIT-slides.pptx"))
    ap.add_argument("--out", default=os.path.join(HERE, "f26-AIAD-ReFIT-slides-v2.pptx"))
    ap.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    a = ap.parse_args()
    if os.path.abspath(a.src) == os.path.abspath(a.out):
        sys.exit("refusing: --out must differ from --src (the source deck is never changed)")
    if os.path.exists(a.out) and not a.force:
        sys.exit(f"refusing: {a.out} exists; pass --force to overwrite")

    prs = Presentation(a.src)
    print(f"template: {a.src} ({len(prs.slides)} slides)")
    ids = prs.slides._sldIdLst
    for sld in list(ids)[1:]:  # keep the title slide
        prs.part.drop_rel(sld.rId)
        ids.remove(sld)
    n_footer = set_footer(prs)
    print(f"footer: '{FOOTER_OLD}' -> '{FOOTER_NEW}' in {n_footer} shape(s)"
          + ("" if n_footer else "  WARNING: marking text not found; footer unchanged"))
    layout = next(l for l in prs.slide_layouts if l.name == "Title Only")
    for n, build in enumerate(SLIDES, 2):
        s = prs.slides.add_slide(layout)
        build(s)
        ok = add_slide_number(s, n)
        print(f"[{n:2}/{len(SLIDES) + 1}] {s.shapes.title.text}"
              + ("" if ok else "  WARNING: no slide-number placeholder in the layout"))
    prs.save(a.out)

    # self-check: reopen and summarize
    chk = Presentation(a.out)
    print(f"\nwrote {a.out}: {len(chk.slides)} slides")
    for n, s in enumerate(chk.slides, 1):
        charts = sum(1 for sh in s.shapes if sh.has_chart)
        tables = sum(1 for sh in s.shapes if sh.has_table)
        eqs = sum(1 for sh in s.shapes if sh.name.startswith("LaTeX "))
        num = any(sh.is_placeholder
                  and sh.placeholder_format.type == PP_PLACEHOLDER.SLIDE_NUMBER
                  for sh in s.shapes)
        t = s.shapes.title.text if s.shapes.title is not None else "(no title)"
        print(f"  {n:2}. {t[:64]:64}  shapes={len(s.shapes):2} charts={charts} "
              f"tables={tables} latex={eqs} number={'yes' if num else 'no'}")
    assert len(chk.slides) == 1 + len(SLIDES), "unexpected slide count"
    print("OK")


if __name__ == "__main__":
    main()
