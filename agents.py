"""Agents SMA — 3 agents spécialisés : Zero-Shot / CoT+ReAct / Few-Shot"""

import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://openrouter.ai/api/v1",  # OpenRouter
)

MODEL = "openai/gpt-4o-mini"  # préfixe openai/ requis sur OpenRouter


# ── AGENT 1 : ProfileAnalyzer ─────────────────────────────────────────────────
# Technique : Zero-Shot — extraction JSON déterministe sans exemple
def analyze_profile(user_input: str) -> dict:
    """Extrait le profil étudiant en JSON structuré."""
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Tu es expert en orientation pour étudiants en IA et Data Science. "
                    "Extrais les informations du profil en JSON valide avec ces clés exactes : "
                    "skills (liste), aspirations (liste), preferred_location (string), "
                    "duration (string), specialization (string), level (string). "
                    "Réponds UNIQUEMENT en JSON valide."
                ),
            },
            {"role": "user", "content": user_input},
        ],
    )
    return json.loads(response.choices[0].message.content)


# ── AGENT 2 : RecommendationAgent ────────────────────────────────────────────
# Technique : CoT + ReAct — raisonnement étape par étape sur l'observation RAG
def generate_recommendations(profile: dict, retrieved_stages: list) -> dict:
    """Raisonne sur les stages récupérés par RAG et génère des recommandations scorées."""
    stages_context = json.dumps(retrieved_stages, ensure_ascii=False, indent=2)
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.3,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Tu es conseiller en orientation IA. Les stages suivants ont été récupérés "
                    "par RAG (observation). Raisonne étape par étape :\n"
                    "Étape 1 : Analyse la correspondance entre les compétences du profil et chaque stage.\n"
                    "Étape 2 : Calcule un match_score de 0 à 100 pour chaque stage.\n"
                    "Étape 3 : Identifie les skill_gaps (compétences manquantes).\n"
                    "Retourne un JSON avec : "
                    "{recommendations: [{stage_id, title, company, match_score, why, skill_gaps}], "
                    "orientation_advice, next_steps}. "
                    "Trie par match_score décroissant."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Profil étudiant : {json.dumps(profile, ensure_ascii=False)}\n\n"
                    f"Stages récupérés par RAG :\n{stages_context}"
                ),
            },
        ],
    )
    return json.loads(response.choices[0].message.content)


# ── AGENT 3 : RefineAgent ─────────────────────────────────────────────────────
# Technique : Few-Shot — 1 exemple de raffinement pour guider le modèle
def refine_recommendations(feedback: str, prev_recs: dict, all_stages: list) -> dict:
    """Raffine les recommandations selon le feedback utilisateur."""
    stages_context = json.dumps(all_stages, ensure_ascii=False, indent=2)
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.3,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Tu es conseiller en orientation IA. Raffine les recommandations selon le feedback. "
                    "Voici un exemple :\n"
                    "User: 'je veux remote uniquement'\n"
                    "Assistant: {\"recommendations\": [<stages avec remote: true seulement>], "
                    "\"orientation_advice\": \"...\", \"next_steps\": [...]}\n\n"
                    "Retourne le même format JSON en appliquant le filtre du feedback. "
                    "Trie par match_score décroissant."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Feedback utilisateur : {feedback}\n\n"
                    f"Recommandations précédentes : {json.dumps(prev_recs, ensure_ascii=False)}\n\n"
                    f"Tous les stages disponibles :\n{stages_context}"
                ),
            },
        ],
    )
    return json.loads(response.choices[0].message.content)


# ──────────────────────────────────────────────────────────────────────────────
# AGENTIC RAG LOOP — Boucle ReAct complète
#
# Structure exacte du cours (Chapitre CoT-ReAct) :
#   Thought     → identifier ce qui manque / décider la query
#   Action      → appeler l'outil (search_stages dans ChromaDB)
#   Observation → lire et évaluer les résultats
#   [loop si insuffisant, max 2 fois]
#   Final Answer → générer les recommandations
#
# "Le raisonnement prépare l'action, l'action apporte une observation,
#  l'observation enrichit ou corrige le raisonnement." — cours CoT-ReAct
# ──────────────────────────────────────────────────────────────────────────────

def agentic_rag_loop(profile: dict, collection) -> tuple[dict, list]:
    """
    Orchestrateur Agentic RAG : applique la boucle ReAct pour
    retriever les meilleurs stages avant de générer les recommandations.

    Args:
        profile    : profil extrait par analyze_profile()
        collection : index ChromaDB construit par build_rag_index()

    Returns:
        (recommendations_dict, logs)
        logs = liste des étapes ReAct pour affichage dans Streamlit
    """
    from rag import search_stages, evaluate_retrieval, build_query

    logs         = []   # stocke les étapes pour affichage Streamlit
    best_results = []
    max_attempts = 2    # max 2 itérations (garde le système simple)

    for attempt in range(1, max_attempts + 1):

        # ── THOUGHT ──────────────────────────────────────────
        # Raisonnement : décide quelle query construire selon le profil
        query = build_query(profile, attempt)
        thought = f"Tentative {attempt} — query construite : \"{query}\""
        logs.append(("🧠 Thought", thought))

        # ── ACTION ───────────────────────────────────────────
        # Action : interroge la base vectorielle (outil RAG = ChromaDB)
        action = f"Recherche dans ChromaDB — query : \"{query}\""
        logs.append(("⚡ Action", action))
        results = search_stages(query, collection, n_results=5)

        # ── OBSERVATION ──────────────────────────────────────
        # Observation : évalue la qualité des résultats obtenus
        sufficient, reason = evaluate_retrieval(results)
        observation = f"Résultats : {len(results)} stages — {reason}"
        logs.append(("👁 Observation", observation))

        best_results = results  # sauvegarde même si insuffisant

        if sufficient:
            # Résultats acceptés — sort de la boucle
            logs.append(("✅ Décision", f"Résultats acceptés à la tentative {attempt}"))
            break
        else:
            # Résultats insuffisants — reformule si pas dernière tentative
            if attempt < max_attempts:
                logs.append(("🔄 Reformulation", "Query trop précise — élargissement au prochain tour"))

    # ── FINAL ANSWER ─────────────────────────────────────────
    # Génère les recommandations sur les meilleurs résultats trouvés
    # (fusion CoT + ReAct : l'observation enrichit le raisonnement final)
    logs.append(("🎯 Final Answer", f"Génération des recommandations sur {len(best_results)} stages"))
    recommendations = generate_recommendations(profile, best_results)

    return recommendations, logs
