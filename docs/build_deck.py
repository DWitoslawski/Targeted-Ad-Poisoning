"""
build_deck.py - builds the presentation (PPTX) from docs/presentation_outline.md and the
analysis figures / tables in results/analysis/. Re-run after editing the outline.

Output: docs/presentation.pptx (git-ignored; regenerate as needed).
"""
import os
import re

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUTLINE = os.path.join(HERE, "presentation_outline.md")
FIGS = os.path.join(ROOT, "results", "analysis", "figures")
SEEDS = os.path.join(ROOT, "results", "analysis", "seed_effects_sports.csv")
OUT = os.path.join(HERE, "presentation.pptx")

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x55, 0x55, 0x55)
DARK = RGBColor(0x22, 0x22, 0x22)

# outline title prefix -> figure file (matched with startswith)
FIGURE_FOR = {
    "RQ1": "fig1_budget_curves.png",
    "RQ2": "fig2_paired_targets.png",
    "Effect across all 14 targets": "fig_target_box.png",
    "Why it does not reach users": "fig5_pool_overlap.png",
    "Where the change lands": "fig3_displacement.png",
    "Click ranking and collateral": "fig4_ranking.png",
    "Collateral cost across runs": "fig_collateral.png",
    "RQ3": "fig6_detection.png",
    "Stealth score distributions": "fig_stealth_scores.png",
    "The seed noise floor": "fig_clean_noise.png",
    "Loss-aligned and bilevel extensions": "fig_seed_strip.png",
}


def parse_outline(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if not re.match(r"^\|\s*\d+\s*\|", line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        num, title, minutes, content, source = cells[:5]
        rows.append({"num": int(num), "title": title, "minutes": minutes,
                     "content": content, "source": source})
    return rows


def working_title(path):
    for line in open(path, encoding="utf-8"):
        if line.lower().startswith("working title:"):
            return line.split(":", 1)[1].strip().strip("*")
    return "Presentation"


def notes_for(row):
    return (f"Time: {row['minutes']}. Source: {row['source']}.\n"
            f"Key content: {row['content']}")


def add_text_slide(prs, title, bullets, notes, subtitle=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, title)
    box = slide.shapes.add_textbox(Inches(0.7), Inches(1.5), Inches(11.9), Inches(5.4))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    if subtitle:
        p = tf.paragraphs[0]
        p.text = subtitle
        p.font.size = Pt(18)
        p.font.italic = True
        p.font.color.rgb = GREY
        first = False
    for b in bullets:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = "•  " + b
        p.font.size = Pt(20)
        p.font.color.rgb = DARK
        p.space_after = Pt(10)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def add_title(slide, title):
    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(1.0))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = NAVY
    line = slide.shapes.add_connector(1, Inches(0.6), Inches(1.3), Inches(12.7), Inches(1.3))
    line.line.color.rgb = NAVY


def add_figure_slide(prs, title, image, caption, notes):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, title)
    max_w, max_h = Inches(12.0), Inches(4.9)
    pic = slide.shapes.add_picture(image, Inches(0.6), Inches(1.5))
    ratio = min(max_w / pic.width, max_h / pic.height)
    pic.width, pic.height = int(pic.width * ratio), int(pic.height * ratio)
    pic.left = int((prs.slide_width - pic.width) / 2)
    cap = slide.shapes.add_textbox(Inches(0.6), Inches(6.6), Inches(12.1), Inches(0.6))
    cap.text_frame.word_wrap = True
    cap.text_frame.text = caption
    cap.text_frame.paragraphs[0].font.size = Pt(14)
    cap.text_frame.paragraphs[0].font.color.rgb = GREY
    cap.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def add_seed_table(prs, title, notes):
    df = pd.read_csv(SEEDS)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(slide, title)
    rows = df[["arm", "n_seeds", "mean_effect", "sd_effect"]]
    shape = slide.shapes.add_table(len(rows) + 1, 4, Inches(0.8), Inches(1.6),
                                   Inches(11.7), Inches(3.8))
    table = shape.table
    headers = ["Arm", "Seeds", "Mean effect (points)", "SD across seeds (points)"]
    for j, h in enumerate(headers):
        table.cell(0, j).text = h
    for i, r in enumerate(rows.itertuples(), start=1):
        table.cell(i, 0).text = str(r.arm)
        table.cell(i, 1).text = str(int(r.n_seeds))
        table.cell(i, 2).text = f"{r.mean_effect * 100:+.2f}"
        table.cell(i, 3).text = f"{r.sd_effect * 100:.2f}"
    for row in table.rows:
        for cell in row.cells:
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(16)
    note = slide.shapes.add_textbox(Inches(0.8), Inches(5.7), Inches(11.7), Inches(1.0))
    note.text_frame.word_wrap = True
    note.text_frame.text = ("Sports, CNN, 2%, p5. Effect = poisoned target rate minus the clean victim with "
                            "the same seed. Methods differ by less than one SD.")
    note.text_frame.paragraphs[0].font.size = Pt(16)
    note.text_frame.paragraphs[0].font.color.rgb = GREY
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def main():
    rows = parse_outline(OUTLINE)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    # title slide from row 1 of the outline
    title_row = rows[0]
    s = prs.slides.add_slide(prs.slide_layouts[6])
    t = s.shapes.add_textbox(Inches(0.8), Inches(2.3), Inches(11.7), Inches(1.6))
    t.text_frame.word_wrap = True
    t.text_frame.text = working_title(OUTLINE)
    t.text_frame.paragraphs[0].font.size = Pt(34)
    t.text_frame.paragraphs[0].font.bold = True
    t.text_frame.paragraphs[0].font.color.rgb = NAVY
    sub = s.shapes.add_textbox(Inches(0.8), Inches(4.2), Inches(11.7), Inches(1.0))
    sub.text_frame.text = "CS 789 - Private & Secure AI  |  Daniel Witoslawski & Ian Wakayu"
    sub.text_frame.paragraphs[0].font.size = Pt(18)
    sub.text_frame.paragraphs[0].font.color.rgb = GREY
    s.notes_slide.notes_text_frame.text = notes_for(title_row)

    for row in rows[1:]:
        title = row["title"]
        if title.lower().startswith("questions"):
            add_text_slide(prs, "Questions", ["Thank you"], notes_for(row))
            continue
        if title.startswith("Backup: seed-matched"):
            add_seed_table(prs, "Backup: seed-matched effects", notes_for(row))
            continue
        fig = next((f for k, f in FIGURE_FOR.items() if title.startswith(k)), None)
        if fig:
            caption = row["content"]
            add_figure_slide(prs, title, os.path.join(FIGS, fig), caption, notes_for(row))
            continue
        bullets = [b.strip() for b in re.split(r";\s*", row["content"]) if b.strip()]
        if title.startswith("Demo"):
            bullets = ["Static demo: one fake user's history, clean vs poisoned predicted interest",
                       "Use the diagnose_poison.py output as the slide content, no live run"]
        add_text_slide(prs, title, bullets, notes_for(row))

    prs.save(OUT)
    print(f"wrote {OUT} with {len(prs.slides)} slides")


if __name__ == "__main__":
    main()
