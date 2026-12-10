"""Written output: a Word document with the scenario, the scene-by-scene script and a publishing kit."""

import base64
import io
from datetime import date

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ACCENT = RGBColor(0xB8, 0x86, 0x00)


def build(story: str, scenario: dict, script: dict, images: list[dict] | None = None, thumbs: list[str] | None = None) -> bytes:
    images = images or []
    thumbs = thumbs or []
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)

    h = doc.add_heading(script.get("title") or "What-If Short", level=0)
    p = doc.add_paragraph()
    kind = "explainer" if scenario.get("mode") == "explain" else "what-if"
    r = p.add_run(f"A fan-made {kind} for {story} · {len(script['scenes'])} scenes · "
                  f"{sum(float(s['duration_s']) for s in script['scenes']):.0f}s · {date.today():%B %d, %Y}")
    r.italic = True
    r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

    explain = scenario.get("mode") == "explain"
    doc.add_heading("The question" if explain else "The scenario", level=1)
    q = doc.add_paragraph()
    rq = q.add_run(scenario.get("what_if", ""))
    rq.bold = True
    rq.font.size = Pt(14)
    rq.font.color.rgb = ACCENT
    if scenario.get("divergence_point"):
        doc.add_paragraph().add_run("Key canon facts: " if explain else "Divergence point: ").bold = True
        doc.paragraphs[-1].add_run(scenario["divergence_point"])
    if scenario.get("summary"):
        if explain:
            spec = scenario.get("answer_type") in ("speculative", "mixed")
            doc.add_paragraph().add_run("Imagined answer (not shown in canon): " if spec else "Short answer: ").bold = True
        doc.add_paragraph(scenario["summary"])
    for c in scenario.get("consequences") or []:
        doc.add_paragraph(c, style="List Bullet")
    crit = scenario.get("critique") or {}
    if crit:
        doc.add_paragraph().add_run(
            f"Critic scores: canon {crit.get('canon_fidelity')}/10 · plausibility {crit.get('plausibility')}/10 · "
            f"originality {crit.get('originality')}/10 · hook {crit.get('hook')}/10 (overall {crit.get('overall')})").italic = True

    doc.add_heading("Script", level=1)
    for i, sc in enumerate(script["scenes"]):
        doc.add_heading(f"Scene {i + 1} · {sc['duration_s']}s · {sc['mood']}", level=2)
        if i < len(thumbs) and thumbs[i]:
            try:
                doc.add_picture(io.BytesIO(base64.b64decode(thumbs[i])), width=Inches(1.2))
            except Exception:
                pass
        t = doc.add_table(rows=0, cols=2)
        t.style = "Light Grid Accent 1"
        rows = [("On screen", sc["on_screen_text"]), ("Narration", sc["narration"])]
        if sc.get("image_prompt"):
            rows.append(("Image prompt", sc["image_prompt"]))
        if i < len(images) and images[i]:
            src = images[i].get("source", "")
            credit = images[i].get("credit") or ""
            rows.append(("Image source", f"{src}{' · ' + credit if credit else ''}"))
        for k, v in rows:
            cells = t.add_row().cells
            cells[0].text = k
            cells[0].paragraphs[0].runs[0].bold = True
            cells[1].text = v
            cells[0].width = Inches(1.4)
            cells[1].width = Inches(5.0)

    doc.add_heading("Full narration (voice-over)", level=1)
    doc.add_paragraph(" ".join(s["narration"] for s in script["scenes"]))

    doc.add_heading("Publishing kit", level=1)
    for label, val in (("YouTube title", script.get("youtube_title") or script.get("title")),
                       ("Description", script.get("youtube_description") or f"A fan-made what-if about {story}."),
                       ("Hashtags", " ".join(script.get("hashtags") or ["#whatif", "#shorts"]))):
        para = doc.add_paragraph()
        para.add_run(f"{label}: ").bold = True
        para.add_run(val)

    foot = doc.add_paragraph("Fan-made what-if. Not affiliated with the original creators. All text written by AI in original words; no quotes from the source.")
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    foot.runs[0].font.size = Pt(8)
    foot.runs[0].font.color.rgb = RGBColor(0x88, 0x88, 0x88)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
