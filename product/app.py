"""LexGraph — research briefs for Indian property litigators.

    .venv/bin/streamlit run product/app.py

Paste a client's story, or open a held-out example. Every authority in the brief is one of the
retrieved precedents (certified), every quoted fact is checked against the story, every provision
against the predicted set, and each precedent shows how later courts treated it.

Held-out examples run AS OF their decision year with the case itself excluded, and show which of the
system's precedents the court actually cited -- the same setting as product/experiments/.
"""
from __future__ import annotations

import json
import re
import time

import streamlit as st

from src import paths
from product.export import to_docx
from product.pipeline import LexGraph

st.set_page_config(page_title="LexGraph", layout="wide")
P = paths.ROOT / "product"
MATTERS = P / "matters"            # saved analyses, one JSON per matter (gitignored)
MATTERS.mkdir(exist_ok=True)

BADGE = {"GOOD": "🟢 good law", "UNKNOWN": "⚪ no later treatment recorded",
         "DOUBTED": "🟠 doubted", "OVERRULED": "🔴 overruled"}
ASSESS = {"strong": "🟢 strong", "arguable": "🟡 arguable", "weak": "🔴 weak"}


@st.cache_resource(show_spinner="Loading the corpus, indexes and case cards…")
def engine() -> LexGraph:
    return LexGraph(verbose=False)


@st.cache_data
def examples() -> dict:
    nar = {r["case_id"]: r["narrative"] for r in map(json.loads, open(P / "data" / "client_narratives.jsonl"))
           if r["status"] == "ok"}
    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    d = json.loads((P / "data" / "candidates_top50.json").read_text())
    return {c: {"narrative": t, "title": reg[c]["title"], "year": reg[c]["year"],
                "court_cited": d["targets"].get(c, [])} for c, t in nar.items()}


st.title("LexGraph")
st.caption("From a client's story to a research brief in which every authority is real and checkable. "
           "Indian Supreme Court land and property law, 1950–2025.")

with st.sidebar:
    mode = st.radio("Input", ["Your client's story", "Held-out example", "Saved matter"])
    ex = examples()
    case_id, as_of, exclude = None, None, ()
    if mode == "Held-out example":
        opts = {f"{v['year']} · {v['title'][:60]}": k for k, v in sorted(ex.items(), key=lambda kv: kv[1]["year"])}
        case_id = opts[st.selectbox("Case (retold as a client's story)", list(opts))]
        as_of, exclude = ex[case_id]["year"], (case_id,)
        st.caption(f"Runs as of {as_of}: only earlier judgments, the case itself excluded.")
    if mode == "Saved matter":
        saved = sorted(MATTERS.glob("*.json"), reverse=True)
        if not saved:
            st.caption("No saved matters yet.")
        else:
            pick = st.selectbox("Matter", saved, format_func=lambda p: p.stem)
            if st.button("Open"):
                rec = json.loads(pick.read_text())
                st.session_state.update(out=rec["out"], story=rec["story"], matter=rec["matter"], case=None)
    st.divider()
    st.caption("Each run reads the top candidate judgments and has a reasoning model write the brief on ASU "
               "Voyager: about 12-15 minutes per story, chosen for quality over speed.")

default = ex[case_id]["narrative"] if case_id else st.session_state.get("story", "")
matter = st.text_input("Matter name", value=st.session_state.get("matter", ""),
                       placeholder="e.g. Sharma v. DDA — acquisition of Khasra 62")
story = st.text_area("Client's story", value=default, height=220,
                     placeholder="What happened, in the client's words: the property, the documents, "
                                 "what the other side did, what the client wants.")
go = st.button("Prepare brief", type="primary", disabled=not story.strip())

if go:
    with st.spinner("Spotting issues, searching 6,911 judgments, reading the top candidates, checking good law, "
                    "drafting (about 12-15 minutes)…"):
        st.session_state["out"] = engine().analyse(story, as_of_year=as_of, exclude=exclude, defer_display=True)
        st.session_state.update(case=case_id, story=story, matter=matter)

out = st.session_state.get("out")
if out:
    if out.get("error"):
        st.error(out["error"])
        st.stop()
    prec = {p["id"]: p for p in out["precedents"]}
    cert = out["certification"] or {}
    c = st.columns(5)
    sup = cert.get("proposition_supported", 0) + cert.get("proposition_partial", 0)
    tot = sum(v for k, v in cert.items() if k.startswith("proposition_"))
    if "holdings_proposed" in cert:   # verify-first brief: holdings were checked BEFORE the brief was written
        c[4].metric("Holdings verified", f"{cert['holdings_proposed'] - cert['holdings_refused']}/{cert['holdings_proposed']}",
                    help="Every candidate holding was checked against the judgment's own text before writing; "
                         "only the Court's own words certify, and refused holdings never reach the brief")
    else:                             # matters saved before 2026-10-21 (write first, check after)
        c[4].metric("Holdings verified", f"{sup}/{tot}", help="Each case's cited proposition checked against "
                    "the judgment itself; supported only with a verbatim quote")
    c[0].metric("Precedents certified", f"{cert.get('precedent_ok', 0)}/{cert.get('precedent_ok', 0) + cert.get('precedent_refused', 0)}")
    c[1].metric("Facts quoted verbatim", f"{cert.get('fact_ok', 0)}/{cert.get('fact_ok', 0) + cert.get('fact_refused', 0)}")
    c[2].metric("Provisions from prediction", f"{cert.get('provision_ok', 0)}/{cert.get('provision_ok', 0) + cert.get('provision_unverified', 0)}")
    tm = out["timings_s"]
    c[3].metric("Time", f"{sum(v for k, v in tm.items() if k != 'quote display'):.0f}s",
                help="Until the brief was ready" + (f"; quotes then checked in {tm['quote display']:.0f}s"
                                                    if "quote display" in tm else ""))
    a, b2 = st.columns(2)
    name = st.session_state.get("matter") or "brief"
    a.download_button("Download brief (.docx)", to_docx(out, st.session_state.get("story", ""), name),
                      file_name=re.sub(r"[^\w-]+", "_", name)[:60] + ".docx",
                      mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    if b2.button("Save matter"):
        slug = re.sub(r"[^\w-]+", "_", name)[:50]
        f = MATTERS / f"{time.strftime('%Y%m%d-%H%M')}_{slug}.json"
        f.write_text(json.dumps({"matter": name, "story": st.session_state.get("story", ""), "out": out}))
        st.success(f"Saved as {f.stem}")

    tab_b, tab_p, tab_e, tab_m = st.tabs(["Brief", "Precedents", "Elements", "Issue memo"])
    with tab_b:
        b = out["brief"]
        if not b:
            st.error("The brief could not be drafted for this story.")
        else:
            for n, iss in enumerate(b["issues"], 1):
                with st.container(border=True):
                    st.markdown(f"### {n}. {iss['issue']}")
                    st.markdown(f"**Assessment:** {ASSESS.get(iss['assessment'].strip().lower(), iss['assessment'])}")
                    l, r = st.columns(2)
                    l.markdown("**For the client**\n\n" + iss["client_argument"])
                    r.markdown("**The other side will say**\n\n" + iss["opponent_argument"])
                    if iss.get("precedents_checked"):
                        st.markdown("**Authorities**")
                        PROP = {"SUPPORTED": "✅ the judgment supports this", "PARTIAL": "🟡 partly supported",
                                "NOT_SUPPORTED": "❌ the judgment does NOT support this",
                                "UNCLEAR": "❔ could not confirm", "QUOTE_FAILED": "❔ could not confirm"}
                        for x in iss["precedents_checked"]:
                            p = prec.get(x["ref"].strip())
                            if x["certified"] and p:
                                link = f"[{p['title']}]({p['url']})" if p.get("url") else p["title"]
                                st.markdown(f"🔗 {link} — {BADGE[p['good_law']['status']]}")
                                if x.get("proposition"):
                                    v = (x.get("certified") if isinstance(x.get("certified"), str) else "").upper()
                                    st.caption(f"Cited for: {x['proposition']}  ·  **{PROP.get(v, '❔ not checked')}**")
                                    if v in ("SUPPORTED", "PARTIAL"):
                                        for q in (x.get("quotes") or [x.get("quote", "")]):
                                            if q:
                                                st.caption(f"> “{q[:300]}”")
                                        if x.get("missing"):
                                            st.caption(f"ℹ️ Not visible in the quoted words — read the judgment for: {x['missing']}")
                                        elif out.get("display_pending"):
                                            st.caption("⏳ Checking whether these words show the whole holding…")
                            else:
                                st.markdown(f"❌ `{x['ref']}` — refused: not among the retrieved precedents")
                    if iss.get("provisions_checked"):
                        st.markdown("**Provisions:** " + ", ".join(
                            f"`{x['label']}`" + ("" if x["predicted"] else " ⚠️ unverified")
                            for x in iss["provisions_checked"]))
                    for x in iss.get("facts_checked", []):
                        st.caption(("✅ " if x["verbatim"] else "❌ not in the story: ") + f"“{x['quote']}”")
            if b.get("propositions"):
                st.subheader("What the brief had to establish")
                for pr in b["propositions"]:
                    side = "Opponent" if pr["side"].lower().startswith("opp") else "Client"
                    if pr["authorities"]:
                        names = ", ".join(prec[a]["title"] for a in pr["authorities"] if a in prec)
                        st.markdown(f"✅ **{side}:** {pr['proposition']}  \n  _verified authority:_ {names}")
                    else:
                        st.markdown(f"⚠️ **{side}:** {pr['proposition']}  \n  _no verified authority among the "
                                    f"retrieved precedents -- research further before relying on it_")
            if b.get("gaps"):
                st.subheader("Before advising, obtain")
                for g in b["gaps"]:
                    st.markdown(f"- {g}")
            if b.get("refused_holdings"):
                with st.expander(f"Holdings refused by verification ({len(b['refused_holdings'])}) -- never in the brief"):
                    for x in b["refused_holdings"]:
                        t = prec[x["ref"]]["title"] if x["ref"] in prec else x["ref"]
                        st.markdown(f"- **{t}** — proposed for: {x['holding']}  ·  _{x['why']}_")
    with tab_p:
        court = set(ex[st.session_state["case"]]["court_cited"]) if st.session_state.get("case") else set()
        if court:
            hits = sum(1 for p in out["precedents"] if p["doc_id"] in court)
            st.info(f"Held-out check: {hits} of these {len(out['precedents'])} were cited by the court "
                    f"in the real judgment ({len(court)} citable precedents in the corpus).")
        for p in out["precedents"]:
            with st.container(border=True):
                mark = " · ⭐ cited by the court" if p["doc_id"] in court else ""
                read = f" · read {p['read_score']}/100" if p.get("read_score") is not None else ""
                st.markdown(f"**{p['id']}. {p['title']}** ({p['year']}) — relevance {p['relevance']}/3{read} · "
                            f"{BADGE[p['good_law']['status']]}{mark}")
                if p.get("read_why"):
                    st.caption(f"Why it ranks here (from reading the judgment): {p['read_why']}")
                g = p["good_law"]
                st.caption(f"later courts: followed {g['followed']} · distinguished {g['distinguished']} · "
                           f"doubted {g['doubted']} · overruled {g['overruled']}")
                if p["card"]:
                    st.markdown("**Decided:** " + "; ".join(p["card"]["issues_decided"]))
                    st.markdown("**Held:** " + "; ".join(p["card"]["holdings"]))
                for q in g["negative_quotes"]:
                    st.caption(f"⚠️ “{q}”")
                if p.get("url"):
                    st.link_button("Read the judgment", p["url"])
        st.subheader("Predicted provisions")
        st.markdown(", ".join(f"`{s}`" for s in out["provisions"]))
    with tab_e:
        st.caption("Each verdict quotes the client's own words. 'Not satisfied' means a stated fact contradicts "
                   "the element; silence is 'unclear'.")
        for cl in out["elements"]:
            st.markdown(f"#### {cl['claim']}")
            if not cl["elements"]:
                st.caption("No verdict returned for this claim.")
            for e in cl["elements"]:
                icon = {"SATISFIED": "✅", "NOT_SATISFIED": "❌", "UNCLEAR": "❔"}[e["verdict"]]
                st.markdown(f"{icon} **{e['element']}**" + (f" — “{e['quote']}”" if e["quote"] else ""))
    with tab_m:
        m = out["memo"]
        for k in ("issues", "claims", "provisions", "doctrines"):
            st.markdown(f"**{k.title()}**")
            for x in m[k]:
                st.markdown(f"- {x}")
        st.caption("Provisions named in the memo are the model's suggestions and are NOT verified; only 21% "
                   "matched what courts relied on in evaluation. The brief uses predicted provisions instead.")

# B9 display runs after the brief is on screen: the quote checks for cited authorities took most of a
# run's time when they sat between verifying and writing (product/experiments/verify_latency.json)
if out and out.get("display_pending"):
    with st.spinner("Checking that the Court's words shown carry each holding…"):
        engine().show_evidence(out)
    st.rerun()
