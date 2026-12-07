"""Build the 12-slide ReFIT deck (draft v1).

Reads the team deck (default: f26-AIAD-ReFIT-slides.pptx next to this script) as the template,
keeps its title slide, theme and layouts, removes its other slides, and adds 12 slides on the
"Title Only" layout: headline, text, native charts, tables, simple diagrams and speaker notes.
All colors are theme colors, so changing the theme restyles the deck.

Writes a NEW file (default: f26-AIAD-ReFIT-slides-v1.pptx); the source deck is never changed.
Refuses to overwrite the output unless --force is given.

Usage (from the repo root):
    python report/slides/make_deck_v1.py
    python report/slides/make_deck_v1.py --force          # rebuild after edits
Needs python-pptx.
"""
import argparse
import os
import sys

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor  # noqa: F401  (kept for quick local tweaks)
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_THEME_COLOR as TC
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
TITLE_SIZE = 26
WHITE = TC.BACKGROUND_1


# ---------------------------------------------------------------- helpers

def title(s, text):
    t = s.shapes.title
    t.text = text
    for p in t.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(TITLE_SIZE)


def notes(s, text):
    s.notes_slide.notes_text_frame.text = text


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


def arrow(s, x1, y1, x2, y2, color=TC.ACCENT_4, width=2.0):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                               Inches(x2), Inches(y2))
    c.line.color.theme_color = color
    c.line.width = Pt(width)
    tail = OxmlElement("a:tailEnd")
    tail.set("type", "triangle")
    c.line._get_or_add_ln().append(tail)
    return c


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


# ---------------------------------------------------------------- slides

def s01(s):
    title(s, "Robots and wearables need recurrent inference on IMU streams, at the edge")
    tx(s, 0.5, 1.95, 5.6, 3.8, [
        "IMU streams (gait, terrain, activity) must be classified continuously, on the device",
        "Recurrent models fit streams, but a trained RNN is costly to train, and inference on "
        "embedded CPU cores costs time and energy",
        "Can an FPGA-accelerated reservoir do it at lower cost?",
    ], size=20, bullets=True, space_after=14)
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
    tx(s, 7.25, 4.75, 5.45, 1.0, [[
        ("FPGA: ≈ 2.2 µs per sample", {"bold": True, "color": TC.ACCENT_1}),
        (" (279 µs per 128-sample window): about 0.01% of the budget", {}),
    ]], size=14)
    notes(s, "Set the scene in robotics terms: onboard IMU perception. Don't promise "
             "'ultra-low energy'; the numbers come on slide 10.")


def s02(s):
    title(s, "Six questions: can a reservoir replace a trained RNN on an edge FPGA?")
    qs = [
        ("Accuracy and training cost: leaky ESN vs. vanilla RNN?", "slide 6"),
        ("Is UCI HAR a fair stand-in for robot IMU sensing?", "slide 4"),
        ("What does the FPGA take, and does it cost accuracy?", "slides 7–8"),
        ("How much faster than the Arm core on the same board?", "slide 9"),
        ("How much less energy per inference?", "slide 10"),
        ("Is a leaky ESN on an FPGA a suitable alternative for robotics?", "slide 12"),
    ]
    for i, (q, where) in enumerate(qs):
        x = 0.5 + (i % 3) * 4.1
        y = 1.95 + (i // 3) * 2.1
        card(s, x, y, 3.95, 1.9, fill=TC.BACKGROUND_2)
        badge(s, x + 0.15, y + 0.15, f"Q{i + 1}")
        tx(s, x + 0.15, y + 0.55, 3.65, 0.95, [q], size=17)
        tx(s, x + 0.15, y + 1.45, 3.65, 0.35, [f"→ {where}"], size=12, color=TC.ACCENT_2,
           align=PP_ALIGN.RIGHT)
    tx(s, 0.5, 6.2, 12.2, 0.5, [
        "Aim: compare and contrast, not prove that RC is better. Background (cited, not "
        "tested): ESNs and RNNs are both universal approximators."], size=13, color=TC.TEXT_2)
    notes(s, "The aim is compare and contrast, not proving RC superior. Universal "
             "approximation is background, cited only.")


def _cell_panel(s, x0, name, statuses, count):
    card(s, x0, 1.9, 6.0, 3.45, fill=TC.BACKGROUND_2)
    tx(s, x0 + 0.2, 1.98, 4.0, 0.45, [name], size=20, bold=True)
    for bx, label in ((0.2, "Input\n6 ch"), (2.25, "State\n64 units"),
                      (4.3, "Readout\n6 classes")):
        card(s, x0 + bx, 2.85, 1.5, 0.95, label, fill=WHITE, line=TC.ACCENT_4, size=14,
             head=True)
    arrow(s, x0 + 1.72, 3.325, x0 + 2.23, 3.325)
    arrow(s, x0 + 3.77, 3.325, x0 + 4.28, 3.325)
    for px, (wname, trained) in zip((1.5, 2.525, 3.55), statuses):
        card(s, x0 + px, 4.0, 0.95, 0.5, f"{wname}\n{'TRAINED' if trained else 'FROZEN'}",
             fill=TC.ACCENT_1 if trained else TC.ACCENT_3, fg=WHITE, size=10, head=True)
    tx(s, x0 + 0.2, 4.7, 5.6, 0.55, [count], size=15, bold=True)


def s03(s):
    title(s, "A leaky ESN is an RNN whose recurrent weights are never trained")
    _cell_panel(s, 0.5, "Vanilla RNN", [("W_in", True), ("W", True), ("W_out", True)],
                "4,934 values trained · backpropagation through time")
    _cell_panel(s, 6.8, "Leaky ESN", [("W_in", False), ("W", False), ("W_out", True)],
                "390 values trained · ridge regression, closed form")
    card(s, 6.8 + 3.55, 2.5, 0.42, 0.42, "a", fill=TC.ACCENT_6, fg=WHITE, size=14, head=True,
         shape=MSO_SHAPE.OVAL)
    tx(s, 6.8 + 4.0, 2.5, 1.9, 0.42, ["leak: 1/32, 1/64"], size=12, anchor=MSO_ANCHOR.MIDDLE)
    tx(s, 0.5, 5.55, 12.3, 0.5, [
        "x[t] = (1 − a) · x[t−1] + a · tanh(W_in · u[t] + W · x[t−1] + b)        vanilla RNN: a = 1"],
       size=18, align=PP_ALIGN.CENTER)
    tx(s, 0.5, 6.1, 12.3, 0.45, [
        "Same datapath, so the comparison isolates training. That is why the baseline is a "
        "vanilla RNN, not a GRU or LSTM."], size=14, color=TC.TEXT_2, align=PP_ALIGN.CENTER)
    notes(s, "Key design choice: the same datapath, so the comparison isolates training. That "
             "is why we chose a vanilla RNN and not a GRU or LSTM. The leak is a fixed, scalar "
             "update gate.")


def s04(s):
    title(s, "UCI HAR, raw IMU: gravity is what separates the postures")
    tx(s, 0.5, 1.95, 5.4, 2.7, [
        "30 subjects, 6 activities, 50 Hz; 128-sample windows (2.56 s)",
        "Test: 2,947 windows from subjects not seen in training",
        "Inputs: 6 raw channels, total_acc + body_gyro",
    ], size=18, bullets=True, space_after=12)
    badge(s, 0.5, 4.75, "FOUND")
    tx(s, 1.45, 4.68, 4.45, 1.4, [
        "Without gravity (body_acc only), sitting, standing and lying merge into one class. "
        "It changed the team spec."], size=16)
    ch = chart(s, 6.1, 1.9, 6.6, 4.25,
               ["body_acc + body_gyro", "9 channels", "total_acc + body_gyro"],
               [("Test accuracy (%)", (36.48, 73.67, 76.76))], colors=(TC.ACCENT_4,),
               fmt='0.0"%"', chart_title="Test accuracy, same script and machine type",
               vmin=0, vmax=100)
    pt = ch.plots[0].series[0].points[2]
    pt.format.fill.solid()
    pt.format.fill.fore_color.theme_color = TC.ACCENT_1
    tx(s, 6.1, 6.2, 6.6, 0.45, [
        "Reference RNN script (seed 42, own split), Colab Intel Broadwell. Not comparable with "
        "the team-spec RNN."], size=11, color=TC.TEXT_2)
    notes(s, "It changed the team spec. Limits, said once: classification of pre-segmented "
             "windows, a lab and a waist-mounted phone, not control.")


def s05(s):
    title(s, "Three models, four platforms, one board")
    tick = "✓"
    table(s, 0.5, 1.95, 8.1, 2.3, [
        ["", "x86 PC\nNumPy", "Arm A53\nNumPy", "Arm A53\nC/C++", "FPGA\nfixed point"],
        ["Vanilla RNN", tick, tick, tick, tick],
        ["Leaky ESN, a = 1/32", tick, tick, tick, tick],
        ["Leaky ESN, a = 1/64", tick, tick, tick, tick],
    ], widths=(2.5, 1.4, 1.4, 1.4, 1.4), size=14)
    tx(s, 0.5, 4.55, 8.1, 1.9, [
        "All three models: 64-unit state, the same 128-sample windows, batch 1",
        "On the board: accuracy on all 2,947 test windows, latency, power (INA260 monitor)",
        "Arm vs. FPGA is a platform comparison on the same chip",
    ], size=16, bullets=True, space_after=8)
    card(s, 9.0, 1.95, 3.8, 4.2, fill=TC.BACKGROUND_2, line=TC.ACCENT_4)
    tx(s, 9.15, 2.0, 3.5, 0.45, ["KR260 · K26 SOM"], size=18, bold=True)
    card(s, 9.25, 2.6, 3.3, 1.05, "Arm Cortex-A53 × 4\n1 core used", fill=TC.ACCENT_4,
         fg=WHITE, size=15, head=True)
    arrow(s, 10.9, 3.67, 10.9, 3.83)
    card(s, 9.25, 3.85, 3.3, 1.05, "FPGA fabric\n100 MHz", fill=TC.ACCENT_1, fg=WHITE,
         size=15, head=True)
    card(s, 9.25, 5.1, 3.3, 0.8, "INA260 power monitor\nwhole SOM, 5 V", fill=WHITE,
         line=TC.ACCENT_4, size=12, head=True)
    notes(s, "Every hardware number is a board measurement, labeled as such. Arm vs. FPGA is "
             "a platform comparison on the same chip.")


def s06(s):
    title(s, "The ESN reaches 92–95% of the RNN's accuracy, training 8% of the values")
    chart(s, 0.5, 1.9, 7.3, 4.6, ["Vanilla RNN", "ESN a = 1/32", "ESN a = 1/64"],
          [("Test accuracy", (0.857, 0.815, 0.791)), ("Macro-F1", (0.855, 0.812, 0.772))],
          colors=(TC.ACCENT_2, TC.ACCENT_3), fmt="0.000",
          chart_title="Test set, 2,947 windows (float; identical on the FPGA)", vmin=0, vmax=1)
    tx(s, 8.2, 1.9, 4.6, 0.8, ["8%"], size=48, bold=True, color=TC.ACCENT_1)
    tx(s, 8.2, 2.7, 4.6, 0.6, ["of the values trained: 390 vs. 4,934"], size=15)
    tx(s, 8.2, 3.35, 4.6, 0.8, ["193 s"], size=48, bold=True, color=TC.ACCENT_1)
    tx(s, 8.2, 4.15, 4.6, 0.8, [
        "for 240 reservoirs × 11 λ, vs. ≈ 205 s for one RNN configuration (same laptop)"],
       size=15)
    badge(s, 8.2, 5.1, "FOUND")
    tx(s, 9.1, 5.0, 3.7, 1.45, [
        "RNN training is fragile: body-only channels gave 35–60% on 6 machines, same code, "
        "seed and data. The closed-form fit has no long training to amplify this."], size=12)
    notes(s, "Be honest: the RNN is more accurate on this task. The ESN's case is training "
             "cost, stability and retraining only 390 values.")


def s07(s):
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
        tx(s, x, 3.3, 2.85, 1.0, result, size=13, align=PP_ALIGN.CENTER, space_after=2)
    table(s, 0.5, 4.55, 7.4, 1.4, [
        ["Test accuracy", "Vanilla RNN", "ESN a = 1/32", "ESN a = 1/64"],
        ["Float (PC)", "0.8571", "0.8154", "0.7910"],
        ["FPGA (board, all 2,947 windows)", "0.8571", "0.8154", "0.7910"],
    ], widths=(2.9, 1.5, 1.5, 1.5), size=13)
    tx(s, 8.3, 4.55, 4.4, 1.6, [
        "ESN a = 1/64: one window flips right, one flips wrong, so the count of correct "
        "windows is the same",
        "No quantization-aware training was needed",
    ], size=14, bullets=True)
    tx(s, 0.5, 6.2, 12.2, 0.4, [
        "Fixed point: ap_fixed; tanh as a lookup table; readout weights ap_fixed<20,6>"],
       size=12, color=TC.TEXT_2)
    notes(s, "For the ESN at a = 1/64, one window flips right and one flips wrong, so the "
             "count of correct windows is the same. No quantization-aware training was needed.")


def s08(s):
    title(s, "One FPGA IP runs all three models at the same cost")
    row1 = [(0.5, 1.6, "Inputs\n128 × 6", TC.BACKGROUND_2, TC.TEXT_1),
            (2.4, 1.7, "MAC array\nDSP", TC.ACCENT_2, WHITE),
            (4.4, 1.7, "tanh\nlookup (BRAM)", TC.ACCENT_2, WHITE),
            (6.4, 1.7, "Leak\nshift (ESN)", TC.ACCENT_1, WHITE)]
    for x, w, label, fill, fg in row1:
        card(s, x, 2.0, w, 0.95, label, fill=fill, fg=fg, size=14, head=True)
    arrow(s, 2.12, 2.475, 2.38, 2.475)
    arrow(s, 4.12, 2.475, 4.38, 2.475)
    arrow(s, 6.12, 2.475, 6.38, 2.475)
    card(s, 2.4, 3.45, 5.7, 0.85, "State x · 64 units · 128 steps", fill=TC.ACCENT_4,
         fg=WHITE, size=14, head=True)
    arrow(s, 7.25, 2.97, 7.25, 3.43)
    arrow(s, 3.25, 3.43, 3.25, 2.97)
    card(s, 0.5, 3.45, 1.6, 0.85, "Weights:\nconstants in the IP", fill=TC.BACKGROUND_2,
         line=TC.ACCENT_4, size=11, head=True)
    card(s, 2.4, 4.75, 2.6, 0.85, "Readout\n390 values", fill=TC.ACCENT_2, fg=WHITE, size=14,
         head=True)
    card(s, 5.5, 4.75, 2.6, 0.85, "6 logits\n+ class", fill=TC.BACKGROUND_2, size=14,
         head=True)
    arrow(s, 3.7, 4.32, 3.7, 4.73)
    arrow(s, 5.02, 5.175, 5.48, 5.175)
    tx(s, 0.5, 5.85, 7.6, 0.5, [
        "27,862 cycles per window · under 7% of the K26 · timing met at 100 MHz"], size=14)
    table(s, 8.5, 1.95, 4.3, 2.6, [
        ["Post-implementation", "RNN", "ESN 1/32", "ESN 1/64"],
        ["LUT", "6,915", "6,923", "7,131"],
        ["FF", "8,436", "9,378", "9,359"],
        ["DSP", "79", "79", "79"],
        ["BRAM18", "2", "2", "2"],
        ["Setup slack (ns)", "+3.68", "+2.65", "+3.35"],
    ], widths=(1.45, 0.95, 0.95, 0.95), size=12)
    badge(s, 8.5, 4.85, "FOUND")
    tx(s, 9.4, 4.75, 3.4, 0.75, [
        "An RNN is an ESN with a = 1 and trained weights: one IP serves both"], size=13)
    badge(s, 8.5, 5.65, "FOUND")
    tx(s, 9.4, 5.55, 3.4, 0.75, ["A leak a = 2^−k is a shift: no extra cycles"], size=13)
    notes(s, "An RNN is an ESN with a = 1 and trained weights, so at inference the hardware "
             "cost is identical. The ESN's advantage is in training, not in the accelerator. "
             "(Check the interface name against vivado/ before adding it to the diagram.)")


def s09(s):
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
    badge(s, 9.1, 4.35, "FOUND")
    tx(s, 9.1, 4.75, 3.7, 1.3, [
        "In NumPy the ESN looks 2× slower than the RNN; in C/C++ they are equal. The gap is "
        "Python overhead."], size=13)
    tx(s, 0.5, 6.5, 12.2, 0.35, [
        "Arm C/C++: g++ 13.3.0 -O3, 1 core, not hand-tuned (no NEON). x86 PC: Ryzen 7 "
        "9800X3D, 1 thread."], size=11, color=TC.TEXT_2)
    notes(s, "The Arm code is compiled -O3 on one core, not hand-tuned (no NEON); an optimized "
             "build would narrow the gap. Both models cost the same on each platform.")


def s10(s):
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


def s11(s):
    title(s, "Contributions: what we know now")
    card(s, 0.5, 1.9, 6.0, 0.55, "Q · answered (known unknowns)", fill=TC.ACCENT_2,
         fg=WHITE, size=16, head=True)
    card(s, 6.8, 1.9, 6.0, 0.55, "FOUND · along the way (unknown unknowns)", fill=TC.ACCENT_1,
         fg=WHITE, size=16, head=True)
    left = [
        "ESN: 92–95% of the RNN's accuracy, 8% of the values trained, closed form and stable",
        "FPGA: accuracy unchanged, bit-exact on every test window",
        "FPGA vs. Arm, one board: ≈ 11× faster, ≈ 11× less energy (≈ 15× above idle)",
        "UCI HAR: suitable for IMU perception, with known limits",
    ]
    right = [
        "Gravity separates the static postures",
        "RNN training is fragile across CPUs",
        "One IP serves RNN and ESN; the leak is free",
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
             "slide 12.")


def s12(s):
    title(s, "A suitable alternative for IMU perception, not (yet) for control")
    for x, head, col, items in (
        (0.5, "✓  We claim", TC.ACCENT_2, [
            "A leaky ESN on an FPGA classifies IMU streams at the same hardware cost as an RNN",
            "≈ 11× faster and ≈ 11× less energy than the Arm core on the same board",
            "Cheaper and more stable to train, at 4–7 points lower accuracy on this task"]),
        (6.8, "✗  We do not claim", TC.ACCENT_6, [
            "Control or prediction of robot dynamics: no robot data, no control task",
            "A system-level energy saving: these are per-window numbers on one board",
            "That the ESN beats a gated RNN (GRU / LSTM): not tested"]),
    ):
        card(s, x, 1.9, 6.0, 2.75, fill=TC.BACKGROUND_2)
        tx(s, x + 0.2, 1.98, 5.6, 0.45, [[(head, {"bold": True, "color": col})]], size=18)
        tx(s, x + 0.2, 2.5, 5.6, 2.1, items, size=15, bullets=True, space_after=8)
    tx(s, 0.5, 4.85, 3.0, 0.4, ["Next"], size=16, bold=True)
    card(s, 0.5, 5.3, 5.6, 1.15, "v1.1\nSeed spread on test · sparse or fixed-coefficient "
         "reservoir · CPU throughput and memory", fill=TC.ACCENT_4, fg=WHITE, size=13,
         head=True)
    arrow(s, 6.12, 5.875, 6.78, 5.875)
    card(s, 6.8, 5.3, 6.0, 1.15, "Beyond\nGated RNN on the FPGA · RC benchmarks (NARMA, "
         "Mackey-Glass) · on-device readout retraining · real robot data", fill=TC.ACCENT_2,
         fg=WHITE, size=13, head=True)
    notes(s, "End on the question from slide 2: suitable alternative, yes, for perception; "
             "replacement, not shown.")


SLIDES = [s01, s02, s03, s04, s05, s06, s07, s08, s09, s10, s11, s12]


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=os.path.join(HERE, "f26-AIAD-ReFIT-slides.pptx"))
    ap.add_argument("--out", default=os.path.join(HERE, "f26-AIAD-ReFIT-slides-v1.pptx"))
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
    layout = next(l for l in prs.slide_layouts if l.name == "Title Only")
    for i, build in enumerate(SLIDES, 1):
        s = prs.slides.add_slide(layout)
        build(s)
        print(f"[{i:2}/{len(SLIDES)}] {s.shapes.title.text}")
    prs.save(a.out)

    # self-check: reopen and summarize
    chk = Presentation(a.out)
    print(f"\nwrote {a.out}: {len(chk.slides)} slides")
    for n, s in enumerate(chk.slides, 1):
        charts = sum(1 for sh in s.shapes if sh.has_chart)
        tables = sum(1 for sh in s.shapes if sh.has_table)
        t = s.shapes.title.text if s.shapes.title is not None else "(no title)"
        print(f"  {n:2}. {t[:70]:70}  shapes={len(s.shapes):2} charts={charts} tables={tables}")
    assert len(chk.slides) == 1 + len(SLIDES), "unexpected slide count"
    print("OK")


if __name__ == "__main__":
    main()
