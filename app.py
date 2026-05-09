# Orientation & Stages IA — Agentic AI EMSI 4IASDR
# Stack : SMA (3 agents) + RAG (Chunking + Embeddings) + Streamlit
# UI v3 — Dark Premium Design

import json
import streamlit as st
from rag import build_rag_index
from agents import analyze_profile, refine_recommendations, agentic_rag_loop

st.set_page_config(
    page_title="StageAI — EMSI",
    page_icon="\u26a1",
    layout="wide",
    initial_sidebar_state="collapsed"
)


SVG_DEFS = """
<svg width="0" height="0"><defs>
  <linearGradient id="scoreGrad" x1="0%" y1="0%" x2="100%" y2="0%">
    <stop offset="0%"   stop-color="#6366f1"/>
    <stop offset="100%" stop-color="#a855f7"/>
  </linearGradient>
</defs></svg>
"""


css_body = r"""

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', sans-serif; }

.stApp { background: #0a0a0f; color: #e2e8f0; min-height: 100vh; }
#MainMenu, footer, header, .stDeployButton { visibility: hidden !important; }
.block-container { padding: 2rem 2.5rem !important; max-width: 100% !important; }

section[data-testid="column"]:first-child {
    background: rgba(255,255,255,0.03);
    border-right: 1px solid rgba(255,255,255,0.06);
    min-height: 100vh; padding: 2rem 1.5rem !important;
}

.brand { display: flex; align-items: center; gap: 12px; margin-bottom: 2.5rem; padding-bottom: 2rem; border-bottom: 1px solid rgba(255,255,255,0.07); }
.brand-icon { width: 44px; height: 44px; background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%); border-radius: 12px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; box-shadow: 0 0 20px rgba(99,102,241,0.4); }
.brand-text h2 { font-size: 1.1rem; font-weight: 800; color: #f8fafc; line-height: 1.1; letter-spacing: -0.02em; }
.brand-text span { font-size: 0.72rem; color: #64748b; font-weight: 500; text-transform: uppercase; letter-spacing: 0.1em; }

.label { font-size: 0.7rem; font-weight: 700; color: #6366f1; text-transform: uppercase; letter-spacing: 0.12em; margin-bottom: 0.6rem; display: flex; align-items: center; gap: 6px; }
.label::before { content: ''; display: inline-block; width: 4px; height: 4px; border-radius: 50%; background: #6366f1; }

.stTextArea textarea { background: rgba(255,255,255,0.04) !important; border: 1px solid rgba(255,255,255,0.1) !important; border-radius: 12px !important; color: #e2e8f0 !important; font-size: 0.92rem !important; padding: 0.9rem 1rem !important; resize: none !important; transition: all 0.2s ease !important; line-height: 1.6 !important; }
.stTextArea textarea::placeholder { color: #475569 !important; }
.stTextArea textarea:focus { border-color: #6366f1 !important; background: rgba(99,102,241,0.06) !important; box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important; outline: none !important; }

.stTextInput input { background: rgba(255,255,255,0.04) !important; border: 1px solid rgba(255,255,255,0.1) !important; border-radius: 10px !important; color: #e2e8f0 !important; font-size: 0.92rem !important; padding: 0.75rem 1rem !important; transition: all 0.2s ease !important; }
.stTextInput input::placeholder { color: #475569 !important; }
.stTextInput input:focus { border-color: #6366f1 !important; box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important; background: rgba(99,102,241,0.06) !important; outline: none !important; }

.stTextArea label, .stTextInput label { display: none !important; }

.stButton > button[kind="primary"] { background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%) !important; color: white !important; border: none !important; border-radius: 12px !important; padding: 0.8rem 1.5rem !important; font-weight: 700 !important; font-size: 0.92rem !important; box-shadow: 0 4px 20px rgba(99,102,241,0.35) !important; transition: all 0.2s ease !important; width: 100% !important; }
.stButton > button[kind="primary"]:hover { transform: translateY(-1px) !important; box-shadow: 0 8px 30px rgba(99,102,241,0.5) !important; }
.stButton > button:not([kind="primary"]) { background: rgba(255,255,255,0.05) !important; color: #94a3b8 !important; border: 1px solid rgba(255,255,255,0.1) !important; border-radius: 10px !important; font-weight: 600 !important; font-size: 0.88rem !important; width: 100% !important; transition: all 0.2s ease !important; padding: 0.7rem 1.2rem !important; }
.stButton > button:not([kind="primary"]):hover { background: rgba(255,255,255,0.08) !important; border-color: rgba(255,255,255,0.18) !important; color: #e2e8f0 !important; }

.divider { height: 1px; background: rgba(255,255,255,0.06); margin: 1.75rem 0; }

.alert { border-radius: 10px; padding: 0.85rem 1.1rem; font-size: 0.875rem; font-weight: 500; margin: 0.75rem 0; line-height: 1.5; display: flex; align-items: flex-start; gap: 0.6rem; }
.alert-success { background: rgba(16,185,129,0.1); border: 1px solid rgba(16,185,129,0.25); color: #6ee7b7; }
.alert-warning { background: rgba(245,158,11,0.1); border: 1px solid rgba(245,158,11,0.25); color: #fcd34d; }

.profile-summary { background: rgba(99,102,241,0.08); border: 1px solid rgba(99,102,241,0.2); border-radius: 12px; padding: 1rem 1.1rem; margin-top: 0.5rem; }
.profile-summary .row { display: flex; align-items: flex-start; gap: 0.6rem; padding: 0.4rem 0; font-size: 0.82rem; color: #cbd5e1; border-bottom: 1px solid rgba(255,255,255,0.05); flex-wrap: wrap; }
.profile-summary .row:last-child { border-bottom: none; padding-bottom: 0; }
.profile-summary .row strong { color: #818cf8; font-weight: 600; min-width: 90px; flex-shrink: 0; font-size: 0.75rem; white-space: nowrap; }

section[data-testid="column"]:last-child { padding: 2rem 2rem !important; background: transparent; }

.empty-state { display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 60vh; text-align: center; gap: 1rem; }
.empty-icon { width: 80px; height: 80px; background: rgba(99,102,241,0.1); border: 1px solid rgba(99,102,241,0.2); border-radius: 24px; display: flex; align-items: center; justify-content: center; font-size: 2rem; margin-bottom: 0.5rem; }
.empty-state h3 { font-size: 1.3rem; font-weight: 700; color: #f1f5f9; }
.empty-state p  { font-size: 0.9rem; color: #64748b; max-width: 320px; line-height: 1.6; }

.results-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 1.5rem; padding-bottom: 1rem; border-bottom: 1px solid rgba(255,255,255,0.06); }
.results-header h2 { font-size: 1.4rem; font-weight: 800; color: #f8fafc; letter-spacing: -0.02em; }
.count-badge { background: linear-gradient(135deg, #6366f1, #a855f7); color: white; font-size: 0.8rem; font-weight: 700; padding: 0.3rem 0.9rem; border-radius: 9999px; box-shadow: 0 0 12px rgba(99,102,241,0.4); }

.advice-banner { background: linear-gradient(135deg, rgba(99,102,241,0.15) 0%, rgba(168,85,247,0.1) 100%); border: 1px solid rgba(99,102,241,0.3); border-radius: 16px; padding: 1.1rem 1.4rem; margin-bottom: 1.25rem; display: flex; align-items: flex-start; gap: 0.9rem; }
.advice-icon { width: 36px; height: 36px; flex-shrink: 0; background: linear-gradient(135deg, #6366f1, #a855f7); border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1rem; }
.advice-text { font-size: 0.9rem; color: #c7d2fe; line-height: 1.6; font-weight: 500; }

.stExpander { background: rgba(255,255,255,0.02) !important; border: 1px solid rgba(255,255,255,0.07) !important; border-radius: 14px !important; overflow: hidden !important; margin-bottom: 0.75rem !important; }
.stExpander > details > summary { background: transparent !important; color: #94a3b8 !important; font-size: 0.88rem !important; font-weight: 600 !important; padding: 0.9rem 1.2rem !important; cursor: pointer; }
.stExpander > details > summary:hover { color: #e2e8f0 !important; }

.step-row { display: flex; align-items: flex-start; gap: 0.9rem; padding: 0.8rem 0; border-bottom: 1px solid rgba(255,255,255,0.05); color: #cbd5e1; font-size: 0.88rem; line-height: 1.5; }
.step-row:last-child { border-bottom: none; }
.step-num { width: 22px; height: 22px; flex-shrink: 0; background: linear-gradient(135deg, #6366f1, #a855f7); border-radius: 6px; display: flex; align-items: center; justify-content: center; font-size: 0.7rem; font-weight: 800; color: white; margin-top: 1px; }

.trace-row { display: flex; align-items: flex-start; gap: 0.75rem; padding: 0.65rem 0; border-bottom: 1px solid rgba(255,255,255,0.05); font-size: 0.83rem; color: #94a3b8; line-height: 1.5; }
.trace-row:last-child { border-bottom: none; }
.trace-tag { font-size: 0.72rem; font-weight: 700; padding: 0.18rem 0.55rem; border-radius: 5px; white-space: nowrap; flex-shrink: 0; background: rgba(99,102,241,0.2); color: #818cf8; border: 1px solid rgba(99,102,241,0.3); margin-top: 1px; }

.rec-card { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); border-radius: 20px; padding: 1.5rem 1.75rem; margin-bottom: 1rem; transition: all 0.3s cubic-bezier(0.4,0,0.2,1); position: relative; overflow: hidden; cursor: default; }
.rec-card:hover { border-color: rgba(99,102,241,0.35); transform: translateY(-3px); box-shadow: 0 16px 40px rgba(0,0,0,0.4), 0 0 0 1px rgba(99,102,241,0.1); }
.card-accent { position: absolute; top: 0; left: 0; right: 0; height: 2px; background: linear-gradient(90deg, #6366f1, #a855f7); opacity: 0; transition: opacity 0.3s ease; border-radius: 20px 20px 0 0; }
.rec-card:hover .card-accent { opacity: 1; }
.card-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; margin-bottom: 1rem; }
.card-title { font-size: 1.1rem; font-weight: 700; color: #f8fafc !important; line-height: 1.3; margin-bottom: 0.2rem; opacity: 1 !important; }
.card-company { font-size: 0.85rem; color: #94a3b8 !important; font-weight: 500; opacity: 1 !important; }

.match-ring { position: relative; width: 72px; height: 72px; flex-shrink: 0; }
.match-ring svg { transform: rotate(-90deg); width: 72px; height: 72px; }
.match-ring .bg  { fill: none; stroke: rgba(255,255,255,0.07); stroke-width: 5; }
.match-ring .arc { fill: none; stroke: url(#scoreGrad); stroke-width: 5; stroke-linecap: round; }
.match-ring .score-text { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.match-ring .score-val { font-size: 1rem; font-weight: 800; color: #f1f5f9; line-height: 1; }
.match-ring .score-lbl { font-size: 0.55rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }

.badges { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 0.9rem; }
.badge { display: inline-flex; align-items: center; gap: 4px; padding: 0.3rem 0.75rem; border-radius: 6px; font-size: 0.75rem; font-weight: 600; }
.badge-loc    { background: rgba(59,130,246,0.15);  color: #93c5fd; border: 1px solid rgba(59,130,246,0.2); }
.badge-dur    { background: rgba(245,158,11,0.12);  color: #fcd34d; border: 1px solid rgba(245,158,11,0.2); }
.badge-remote { background: rgba(16,185,129,0.12);  color: #6ee7b7; border: 1px solid rgba(16,185,129,0.2); }
.badge-spec   { background: rgba(168,85,247,0.12);  color: #d8b4fe; border: 1px solid rgba(168,85,247,0.2); }

.why-block  { background: rgba(99,102,241,0.08); border-left: 3px solid #6366f1; border-radius: 0 10px 10px 0; padding: 0.75rem 1rem; margin-top: 0.75rem; font-size: 0.85rem; color: #a5b4fc; line-height: 1.5; }
.gaps-block { background: rgba(245,158,11,0.08);  border-left: 3px solid #f59e0b; border-radius: 0 10px 10px 0; padding: 0.75rem 1rem; margin-top: 0.6rem;  font-size: 0.85rem; color: #fcd34d; line-height: 1.5; }

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.12); border-radius: 4px; }

@keyframes fadeUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
.fade-up { animation: fadeUp 0.5s ease-out forwards; }
.stSpinner > div { border-color: #6366f1 transparent transparent transparent !important; }

"""

st.html("<style>" + css_body + "</style>" + SVG_DEFS)


def score_ring(score: int) -> str:
    """
    Cercle de score 100% CSS — pas de SVG gradient (incompatible st.html).
    Utilise conic-gradient natif qui fonctionne dans tous les navigateurs modernes.
    """
    # Couleur selon le score : vert > 70, orange > 45, rouge sinon
    if score >= 70:
        color = "#6366f1"
        glow  = "rgba(99,102,241,0.4)"
    elif score >= 45:
        color = "#f59e0b"
        glow  = "rgba(245,158,11,0.4)"
    else:
        color = "#ef4444"
        glow  = "rgba(239,68,68,0.3)"

    return (
        f'<div style="'
        f'width:72px;height:72px;border-radius:50%;flex-shrink:0;'
        f'background:conic-gradient({color} {score}%, rgba(255,255,255,0.07) {score}%);'
        f'display:flex;align-items:center;justify-content:center;'
        f'box-shadow:0 0 16px {glow};position:relative;">'
        f'<div style="'
        f'width:56px;height:56px;border-radius:50%;background:#0a0a0f;'
        f'display:flex;flex-direction:column;align-items:center;justify-content:center;gap:1px;">'
        f'<span style="font-size:1rem;font-weight:800;color:#f1f5f9;line-height:1">{score}</span>'
        f'<span style="font-size:0.5rem;color:#64748b;font-weight:700;text-transform:uppercase;letter-spacing:0.05em">match</span>'
        f'</div></div>'
    )


# ── Init RAG (once at startup) ────────────────────────────────────────────────
if "rag_collection" not in st.session_state:
    with st.spinner("Initialisation de l'index RAG..."):
        st.session_state.rag_collection = build_rag_index("data/stages.json")
        with open("data/stages.json", "r", encoding="utf-8") as f:
            st.session_state.all_stages = json.load(f)

for key, val in [("recommendations", None), ("react_logs", []), ("profile", None)]:
    if key not in st.session_state:
        st.session_state[key] = val


# ── 2-column layout (1/3 left + 2/3 right) ───────────────────────────────────
col_left, col_right = st.columns([1, 2.2], gap="medium")


# ═════════════════════════════════════════════════════════════════════════════
# LEFT — Input Panel
# ═════════════════════════════════════════════════════════════════════════════
with col_left:
    st.html(
        '<div class="brand">'
        '<div class="brand-icon">⚡</div>'
        '<div class="brand-text"><h2>StageAI</h2><span>EMSI · 4IASDR · Agentic RAG</span></div>'
        '</div>'
    )

    st.html('<div class="label">Ton profil</div>')
    user_input = st.text_area(
        "p", height=160, label_visibility="collapsed",
        placeholder="4ème année IA à Rabat. Python, TensorFlow, NLP, SQL. Stage 4-6 mois, remote ou Casablanca."
    )

    if st.button("⚡  Trouver mes stages", type="primary", use_container_width=True):
        if not user_input.strip():
            st.html('<div class="alert alert-warning">⚠️ Décris ton profil d\'abord.</div>')
        else:
            with st.spinner("Agents IA en cours d'analyse..."):
                profile = analyze_profile(user_input)
                recs, logs = agentic_rag_loop(profile, st.session_state.rag_collection)
                st.session_state.recommendations = recs
                st.session_state.react_logs      = logs
                st.session_state.profile         = profile
            st.html('<div class="alert alert-success">✓ Analyse terminée avec succès</div>')

    st.html('<div class="divider"></div>')
    st.html('<div class="label">Raffiner</div>')

    feedback = st.text_input(
        "f", label_visibility="collapsed",
        placeholder="Ex : uniquement remote · NLP seulement · Casablanca"
    )

    if st.button("↺  Raffiner les résultats", use_container_width=True):
        if not st.session_state.recommendations:
            st.html('<div class="alert alert-warning">⚠️ Lance d\'abord une recherche.</div>')
        elif not feedback.strip():
            st.html('<div class="alert alert-warning">⚠️ Saisis un feedback.</div>')
        else:
            with st.spinner("Raffinement..."):
                st.session_state.recommendations = refine_recommendations(
                    feedback, st.session_state.recommendations, st.session_state.all_stages
                )
            st.html('<div class="alert alert-success">✓ Résultats raffinés</div>')

    # Detected profile summary
    if st.session_state.profile:
        p          = st.session_state.profile
        skills_str = ", ".join(p.get("skills", [])[:5]) or "—"
        spec       = p.get("specialization_interest", p.get("specialization", "—"))
        loc        = p.get("preferred_location", "—")
        st.html(
            '<div class="divider"></div>'
            '<div class="label">Profil détecté</div>'
            '<div class="profile-summary">'
            f'<div class="row"><strong>Spécialisation</strong>{spec}</div>'
            f'<div class="row"><strong>Compétences</strong>{skills_str}</div>'
            f'<div class="row"><strong>Localisation</strong>{loc}</div>'
            '</div>'
        )


# ═════════════════════════════════════════════════════════════════════════════
# RIGHT — Results Panel
# ═════════════════════════════════════════════════════════════════════════════
with col_right:
    if st.session_state.recommendations is None:
        st.html(
            '<div class="empty-state">'
            '<div class="empty-icon">🔍</div>'
            '<h3>Prêt à trouver ton stage ?</h3>'
            '<p>Décris ton profil dans le panneau de gauche et nos agents IA feront le reste.</p>'
            '</div>'
        )
    else:
        recs  = st.session_state.recommendations
        items = recs.get("recommendations", [])

        # Results header with count badge
        label = "stage" if len(items) == 1 else "stages"
        st.html(
            '<div class="results-header">'
            '<h2>Résultats personnalisés</h2>'
            f'<span class="count-badge">{len(items)} {label}</span>'
            '</div>'
        )

        # Orientation advice banner
        if recs.get("orientation_advice"):
            st.html(
                '<div class="advice-banner">'
                '<div class="advice-icon">💡</div>'
                f'<div class="advice-text">{recs["orientation_advice"]}</div>'
                '</div>'
            )

        # Next steps expander
        if recs.get("next_steps"):
            with st.expander("📋  Prochaines étapes recommandées", expanded=False):
                steps = recs["next_steps"]
                if isinstance(steps, str):
                    steps = [s.strip() for s in steps.split("\n") if s.strip()]
                html = "".join(
                    f'<div class="step-row"><div class="step-num">{i}</div><div>{s}</div></div>'
                    for i, s in enumerate(steps, 1)
                )
                st.html(html)

        # ReAct trace expander
        if st.session_state.get("react_logs"):
            with st.expander("🧠  Trace Agentic RAG — Boucle ReAct", expanded=False):
                html = "".join(
                    f'<div class="trace-row"><span class="trace-tag">{n}</span><span>{d}</span></div>'
                    for n, d in st.session_state.react_logs
                )
                st.html(html)

        st.html('<div class="divider"></div>')

        # Recommendation cards
        for idx, rec in enumerate(items):
            stage   = next((s for s in st.session_state.all_stages if s["id"] == rec.get("stage_id")), {})
            score   = rec.get("match_score", 0)
            title   = rec.get("title",   stage.get("title",   "Stage"))
            company = rec.get("company", stage.get("company", ""))

            # Badges
            badges = ""
            if stage.get("location"):
                badges += f'<span class="badge badge-loc">📍 {stage["location"]}</span>'
            if stage.get("duration"):
                badges += f'<span class="badge badge-dur">⏱ {stage["duration"]}</span>'
            if stage.get("remote"):
                badges += '<span class="badge badge-remote">🌐 Remote</span>'
            if stage.get("specialization"):
                badges += f'<span class="badge badge-spec">✦ {stage["specialization"]}</span>'

            why_html = ""
            if rec.get("why"):
                why_html = f'<div class="why-block"><strong>Pourquoi ce stage ?</strong> {rec["why"]}</div>'

            gaps_html = ""
            gaps      = rec.get("skill_gaps", [])
            if gaps:
                g = ", ".join(gaps) if isinstance(gaps, list) else gaps
                gaps_html = f'<div class="gaps-block"><strong>À développer :</strong> {g}</div>'

            st.html(
                f'<div class="rec-card fade-up" style="animation-delay:{idx*0.07}s">'
                '<div class="card-accent"></div>'
                '<div class="card-header">'
                '<div>'
                f'<div class="card-title">{title}</div>'
                f'<div class="card-company">{company}</div>'
                '</div>'
                f'{score_ring(score)}'
                '</div>'
                f'<div class="badges">{badges}</div>'
                f'{why_html}'
                f'{gaps_html}'
                '</div>'
            )
