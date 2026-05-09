"""RAG Pipeline — ChromaDB in-memory + sentence-transformers embeddings"""

import json
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Modèle d'embeddings léger et performant
_model = SentenceTransformer("all-MiniLM-L6-v2")


def build_rag_index(filepath: str):
    """Charge stages.json, chunk les textes, et indexe dans ChromaDB in-memory."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            stages = json.load(f)

        # Texte de chaque stage = titre + description + compétences
        texts = []
        ids = []
        metadatas = []
        for stage in stages:
            text = (
                stage["title"]
                + " "
                + stage["description"]
                + " "
                + " ".join(stage["required_skills"])
            )
            texts.append(text)
            ids.append(stage["id"])
            metadatas.append({k: str(v) for k, v in stage.items() if k != "description"})

        # Chunking avec overlap de ~17% pour préserver le contexte aux frontières
        splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        chunked_texts = []
        chunked_ids = []
        chunked_metas = []
        for i, text in enumerate(texts):
            chunks = splitter.split_text(text)
            for j, chunk in enumerate(chunks):
                chunked_texts.append(chunk)
                chunked_ids.append(f"{ids[i]}_c{j}")
                chunked_metas.append(metadatas[i])

        # Embeddings via sentence-transformers
        embeddings = _model.encode(chunked_texts).tolist()

        # Indexation dans ChromaDB in-memory
        client = chromadb.Client()
        # Supprime la collection si elle existe déjà (re-run safe)
        try:
            client.delete_collection("stages")
        except Exception:
            pass
        collection = client.create_collection("stages")
        collection.add(
            documents=chunked_texts,
            embeddings=embeddings,
            ids=chunked_ids,
            metadatas=chunked_metas,
        )
        return collection

    except Exception as e:
        raise RuntimeError(f"Erreur build_rag_index : {e}")


def search_stages(query: str, collection, n_results: int = 5) -> list[dict]:
    """Encode la query et retourne les top-N stages par cosine similarity."""
    try:
        query_embedding = _model.encode([query]).tolist()
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        stages = []
        seen_ids = set()
        for meta in results["metadatas"][0]:
            stage_id = meta.get("id")
            if stage_id not in seen_ids:
                seen_ids.add(stage_id)
                # Convertit required_skills de string vers liste si besoin
                meta_copy = dict(meta)
                if isinstance(meta_copy.get("required_skills"), str):
                    meta_copy["required_skills"] = [
                        s.strip() for s in meta_copy["required_skills"].strip("[]'").split("', '")
                    ]
                if isinstance(meta_copy.get("remote"), str):
                    meta_copy["remote"] = meta_copy["remote"].lower() == "true"
                stages.append(meta_copy)
        return stages

    except Exception as e:
        raise RuntimeError(f"Erreur search_stages : {e}")


# ──────────────────────────────────────────────────────────────────────────────
# AGENTIC RAG — Couche de raisonnement au-dessus du RAG de base
# Pattern ReAct (cours) : raisonnement + action + observation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_retrieval(results: list) -> tuple[bool, str]:
    """
    Thought interne : évalue si les résultats RAG sont suffisants.
    Retourne (suffisant: bool, raison: str).

    Critères (inspirés du cours sur la qualité du retrieval) :
    - Au moins 3 résultats retournés
    - Au moins 1 résultat avec distance cosine < 1.0 (bonne similarité)
    """
    # Pas assez de résultats
    if len(results) < 3:
        return False, f"Seulement {len(results)} résultat(s) — minimum requis : 3"

    # Vérifie les distances cosine (ChromaDB : distance < 1.0 = bon match)
    distances = [r.get("distance", 999) for r in results]
    best_distance = min(distances)

    if best_distance > 1.0:
        # Aucun résultat suffisamment similaire — reformuler la query
        return False, f"Meilleure similarité trop faible (distance={best_distance:.2f} > 1.0)"

    return True, f"OK — {len(results)} résultats, meilleure distance={best_distance:.2f}"


def build_query(profile: dict, attempt: int) -> str:
    """
    Construit la query RAG selon la tentative (logique CoT du cours).

    Attempt 1 → Query précise : spécialisation + compétences + lieu
    Attempt 2 → Query large  : fallback sur compétences générales IA
    (si tentative 1 échoue, on élargit le raisonnement — même logique que CoT)
    """
    skills   = " ".join(profile.get("skills", [])[:3])    # top 3 skills
    spec     = profile.get("specialization_interest", profile.get("specialization", ""))
    location = profile.get("preferred_location", "")

    if attempt == 1:
        # Query précise — raisonnement ciblé
        return f"{spec} {skills} {location}".strip()
    else:
        # Query large — fallback si attempt 1 insuffisant
        return f"stage ingénierie IA data science {skills}".strip()
