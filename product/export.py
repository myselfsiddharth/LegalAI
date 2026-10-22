"""Export a LexGraph analysis as a Word research brief a lawyer can file, edit and share.

Every authority carries its certification mark and good-law status; quotes from the client's story
are marked verbatim or not; the judgment links are kept. Formatting: A4, 1-inch margins, Times New
Roman 12pt -- the house style the project already uses for written work.
"""
from __future__ import annotations

import io
from datetime import date

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

STATUS = {"GOOD": "good law", "UNKNOWN": "no later treatment recorded", "DOUBTED": "DOUBTED by a later court",
          "OVERRULED": "OVERRULED -- do not rely"}


def to_docx(out: dict, story: str, matter: str = "") -> bytes:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(1))
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(12)

    h = doc.add_heading(f"Research brief{': ' + matter if matter else ''}", level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    doc.add_paragraph(f"Prepared {date.today():%d %B %Y} with LexGraph. Every precedent below was retrieved "
                      "from the Supreme Court corpus and certified; quotes are checked against the client's "
                      "account. This is research support, not legal advice.")
    prec = {p["id"]: p for p in out["precedents"]}

    doc.add_heading("Client's account", level=2)
    doc.add_paragraph(story)

    b = out.get("brief") or {}
    for n, iss in enumerate(b.get("issues", []), 1):
        doc.add_heading(f"Issue {n}: {iss['issue']}", level=2)
        doc.add_paragraph(f"Assessment: {iss['assessment']}")
        p = doc.add_paragraph()
        p.add_run("For the client. ").bold = True
        p.add_run(iss["client_argument"])
        p = doc.add_paragraph()
        p.add_run("The other side will argue. ").bold = True
        p.add_run(iss["opponent_argument"])
        if iss.get("precedents_checked"):
            doc.add_paragraph("Authorities:")
            for x in iss["precedents_checked"]:
                pp = prec.get(x["ref"].strip())
                if x["certified"] and pp:
                    doc.add_paragraph(f"{pp['title']} ({pp['year']}) -- real and retrievable; {STATUS[pp['good_law']['status']]}"
                                      + (f"; {pp['url']}" if pp.get("url") else ""), style="List Bullet")
                    if x.get("proposition"):
                        v = str(x.get("certified")).upper()
                        verdict = {"SUPPORTED": "holding verified against the judgment",
                                   "PARTIAL": "partly supported by the judgment",
                                   "NOT_SUPPORTED": "NOT supported by the judgment -- do not rely"}.get(v, "holding not confirmed")
                        doc.add_paragraph(f"Cited for: {x['proposition']} [{verdict}]")
                        if v in ("SUPPORTED", "PARTIAL"):
                            for q in (x.get("quotes") or [x.get("quote", "")]):
                                if q:
                                    doc.add_paragraph(f"\u201c{q[:300]}\u201d")
                            if x.get("missing"):
                                doc.add_paragraph(f"Not visible in the quoted words -- read the judgment for: {x['missing']}")
                else:
                    doc.add_paragraph(f"{x['ref']} -- REFUSED: not among the retrieved precedents", style="List Bullet")
        if iss.get("provisions_checked"):
            doc.add_paragraph("Provisions: " + ", ".join(
                x["label"] + ("" if x["predicted"] else " (unverified)") for x in iss["provisions_checked"]))
        for x in iss.get("facts_checked", []):
            doc.add_paragraph(("Verbatim: " if x["verbatim"] else "NOT in the account: ") + f"“{x['quote']}”",
                              style="List Bullet")
    if b.get("propositions"):
        doc.add_heading("What the brief had to establish", level=2)
        for pr in b["propositions"]:
            side = "Opponent" if pr["side"].lower().startswith("opp") else "Client"
            if pr["authorities"]:
                names = "; ".join(prec[a]["title"] for a in pr["authorities"] if a in prec)
                doc.add_paragraph(f"{side}: {pr['proposition']} -- verified authority: {names}", style="List Bullet")
            else:
                doc.add_paragraph(f"{side}: {pr['proposition']} -- NO verified authority among the retrieved "
                                  f"precedents; research further before relying on it", style="List Bullet")
    if b.get("gaps"):
        doc.add_heading("Before advising, obtain", level=2)
        for g in b["gaps"]:
            doc.add_paragraph(g, style="List Bullet")
    if b.get("refused_holdings"):
        doc.add_heading("Holdings refused by verification (not relied on above)", level=2)
        for x in b["refused_holdings"]:
            t = prec[x["ref"]]["title"] if x["ref"] in prec else x["ref"]
            doc.add_paragraph(f"{t} -- proposed for: {x['holding']} [{x['why']}]", style="List Bullet")

    doc.add_heading("Precedents considered", level=2)
    for pp in out["precedents"]:
        doc.add_paragraph(f"{pp['id']}. {pp['title']} ({pp['year']}) -- {STATUS[pp['good_law']['status']]}",
                          style="List Number")
        if pp.get("card"):
            doc.add_paragraph("Held: " + "; ".join(pp["card"]["holdings"]))
    doc.add_heading("Predicted provisions", level=2)
    doc.add_paragraph(", ".join(out.get("provisions", [])))

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
