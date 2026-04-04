"""
Vector store builder and retrieval service for ICD-10 G-code coding.

Design: 11 Chroma collections, one per ICD-10 G-code cluster,
matching the official structure:
  G00-G09  Inflammatory diseases of the central nervous system
  G10-G14  Systemic atrophies primarily affecting the central nervous system
  G20-G26  Extrapyramidal and movement disorders
  G30-G32  Other degenerative diseases of the nervous system
  G35-G37  Demyelinating diseases of the central nervous system
  G40-G47  Episodic and paroxysmal disorders
  G50-G59  Nerve, nerve root and plexus disorders
  G60-G65  Polyneuropathies and other disorders of the peripheral nervous system
  G70-G73  Diseases of myoneural junction and muscle
  G80-G83  Cerebral palsy and other paralytic syndromes
  G89-G99  Other disorders of the nervous system
  Cluster reference: https://www.icd10data.com/ICD10CM/Codes/G00-G99

Each document's page_content = long_description; metadata includes
icd_code, short_description, and cluster name for traceability.

????? - For retrieval, all 11 collections are queried in parallel and results
are merged and re-sorted by similarity score, giving a global top-k
across the full code set.
"""

import csv
import json
import os

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from rank_bm25 import BM25Okapi

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from openai import OpenAI

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

_openai_client: OpenAI | None = None


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI()
    return _openai_client

# Ensure NLTK data is available
for _pkg in ("stopwords", "punkt_tab"):
    try:
        nltk.data.find(f"corpora/{_pkg}" if _pkg == "stopwords" else f"tokenizers/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

_stemmer = PorterStemmer()
_stop_words = set(stopwords.words("english"))

CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chroma_db")
G_CODES_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "g_codes.csv")

# Single shared PersistentClient — avoids HNSW segment reader errors
# that occur when multiple Chroma instances open the same persist dir.
_chroma_client = None


def _get_chroma_client():
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return _chroma_client

# ICD-10 G-code clusters: (start, end, collection_name, label)
CATEGORIES = [
    (0,  9,  "g00_g09", "Inflammatory diseases of the central nervous system"),
    (10, 14, "g10_g14", "Systemic atrophies primarily affecting the central nervous system"),
    (20, 26, "g20_g26", "Extrapyramidal and movement disorders"),
    (30, 32, "g30_g32", "Other degenerative diseases of the nervous system"),
    (35, 37, "g35_g37", "Demyelinating diseases of the central nervous system"),
    (40, 47, "g40_g47", "Episodic and paroxysmal disorders"),
    (50, 59, "g50_g59", "Nerve, nerve root and plexus disorders"),
    (60, 65, "g60_g65", "Polyneuropathies and other disorders of the peripheral nervous system"),
    (70, 73, "g70_g73", "Diseases of myoneural junction and muscle"),
    (80, 83, "g80_g83", "Cerebral palsy and other paralytic syndromes"),
    (89, 99, "g89_g99", "Other disorders of the nervous system"),
]


def _get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model="text-embedding-3-large")


def _cluster_for_code(icd_code: str) -> tuple[str, str] | None:
    """Return (collection_name, cluster_label) for an ICD code, or None if unmatched."""
    # Extract numeric portion after 'G'
    numeric_str = ""
    for ch in icd_code[1:]:
        if ch.isdigit():
            numeric_str += ch
        else:
            break
    if not numeric_str:
        return None
    num = int(numeric_str[:2]) if len(numeric_str) >= 2 else int(numeric_str)
    for start, end, collection_name, label in CATEGORIES:
        if start <= num <= end:
            return collection_name, label
    return None


def _load_g_codes() -> list[dict]:
    codes = []
    with open(G_CODES_CSV, newline="") as f:
        for row in csv.DictReader(f):
            codes.append({
                "icd_code": row["icd_code"].strip(),
                "short_description": row["short_description"].strip(),
                "long_description": row["long_description"].strip(),
                "valid_for_transaction": row["valid_for_transaction"].strip(),
            })
    return codes


def build_vector_store() -> None:
    """
    Build and persist Chroma collections from g_codes.csv.
    Creates one collection per ICD-10 G-code cluster.
    Skips build if all collections already exist and are non-empty.
    """
    embeddings = _get_embeddings()
    codes = _load_g_codes()

    # Group codes by cluster
    groups: dict[str, list[dict]] = {col: [] for _, _, col, _ in CATEGORIES}
    skipped = 0
    for code in codes:
        result = _cluster_for_code(code["icd_code"])
        if result is None:
            skipped += 1
            continue
        collection_name, label = result
        groups[collection_name].append((code, label))

    if skipped:
        print(f"Warning: {skipped} codes did not match any cluster and were skipped.")

    for _, _, collection_name, cluster_label in CATEGORIES:
        entries = groups[collection_name]
        if not entries:
            continue

        documents = []
        ids = []
        for code, label in entries:
            doc = Document(
                page_content=code["long_description"],
                metadata={
                    "icd_code": code["icd_code"],
                    "short_description": code["short_description"],
                    "valid_for_transaction": code["valid_for_transaction"],
                    "cluster": collection_name,
                },
            )
            documents.append(doc)
            ids.append(code["icd_code"])

        Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            collection_name=collection_name,
            client=_get_chroma_client(),
            ids=ids,
        )
        print(f"  [{collection_name}] {len(documents)} codes — {cluster_label}")

    print(f"Vector store built: {len(CATEGORIES)} collections persisted to {CHROMA_PERSIST_DIR}")


# One Chroma instance per collection, created once and reused.
_collection_cache: dict[str, Chroma] = {}


def _get_collection(collection_name: str) -> Chroma:
    if collection_name not in _collection_cache:
        _collection_cache[collection_name] = Chroma(
            collection_name=collection_name,
            embedding_function=_get_embeddings(),
            client=_get_chroma_client(),
        )
    return _collection_cache[collection_name]


def _store_is_built() -> bool:
    """Return True if all collections exist and are non-empty."""
    client = _get_chroma_client()
    existing = {c.name for c in client.list_collections()}
    for _, _, collection_name, _ in CATEGORIES:
        if collection_name not in existing:
            return False
    return True


def ensure_vector_store() -> None:
    """Build the vector store if it hasn't been persisted yet."""
    if not _store_is_built():
        print("Building vector store from g_codes.csv ...")
        build_vector_store()


_FILTER_PROMPT_TEMPLATE = """From this clinical note, extract ONLY quotes that describe active, current, new-onset, or confirmed diagnoses.

Exclude anything negated, resolved, family history, or pre-existing and unchanged.

For each active quote, identify the single most relevant ICD-10 G-code cluster from this list:
- g00_g09: meningitis, encephalitis, CNS infections
- g10_g14: huntington's, systemic atrophies
- g20_g26: parkinson's, movement disorders, tremor
- g30_g32: alzheimer's, dementia
- g35_g37: multiple sclerosis, demyelinating diseases
- g40_g47: epilepsy, seizures, migraine, sleep disorders
- g50_g59: carpal tunnel, nerve root disorders
- g60_g65: polyneuropathies
- g70_g73: neuromuscular disorders
- g80_g83: cerebral palsy, paralytic syndromes
- g89_g99: pain, other nervous system disorders

Note: {note_content}

Return JSON only:
{{
    "findings": [
        {{"quote": "...", "cluster": "g40_g47"}},
        {{"quote": "...", "cluster": "g20_g26"}}
    ]
}}"""


def _extract_active_context(note_text: str) -> list[tuple[str, str]]:
    """
    One LLM call: extract active clinical quotes, each paired with its most
    relevant cluster.

    Returns:
        List of (quote, cluster_name) pairs. Falls back to [(note_text, all_clusters...)]
        if no findings are returned. Invalid cluster names are dropped.
    """
    prompt = _FILTER_PROMPT_TEMPLATE.format(note_content=note_text)
    response = _get_openai_client().chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    parsed = json.loads(response.choices[0].message.content)

    valid_names = {col for _, _, col, _ in CATEGORIES}
    findings = [
        (f["quote"], f["cluster"])
        for f in parsed.get("findings", [])
        if f.get("quote", "").strip() and f.get("cluster") in valid_names
    ]

    # Fallback: search full note across all clusters
    if not findings:
        findings = [(note_text, col) for _, _, col, _ in CATEGORIES]
    print("active context extraction findings:", findings)
    return findings


def retrieve_candidates(note_text: str, k: int = 10) -> list[dict]:
    """
    Dense retrieval with LLM pre-filter:
      1. One LLM call extracts (quote, cluster) pairs — each active clinical
         finding is paired with the single most relevant collection.
      2. Each quote is searched only against its paired cluster.
      3. Results across all (quote, cluster) pairs are merged, deduplicated
         by icd_code (keeping the best score), and sorted by L2 distance.

    Returns a list of dicts: icd_code, short_description, long_description,
    cluster, score.
    """
    ensure_vector_store()
    findings = _extract_active_context(note_text)

    # icd_code → best (lowest L2) result seen so far
    best: dict[str, dict] = {}
    for quote, collection_name in findings:
        store = _get_collection(collection_name)
        results = store.similarity_search_with_score(quote, k=k)
        for doc, score in results:
            icd = doc.metadata["icd_code"]
            if icd not in best or score < best[icd]["score"]:
                best[icd] = {
                    "icd_code": icd,
                    "short_description": doc.metadata["short_description"],
                    "long_description": doc.page_content,
                    "cluster": doc.metadata.get("cluster", ""),
                    "score": score,
                }

    # L2 distance — lower is better; sort ascending
    all_results = sorted(best.values(), key=lambda x: x["score"])
    return all_results


def _preprocess(text: str) -> list[str]:
    """
    Tokenize, lowercase, remove stopwords, apply Porter stemming.

    Design choices:
    - word_tokenize handles punctuation and medical abbreviations better
      than simple split()
    - Stopword removal reduces noise from common words (e.g. "the", "of")
    - Porter stemmer normalises morphological variants (e.g. "inflammation"
      → "inflamm", "inflamed" → "inflam") improving recall for BM25 which
      is purely keyword-based and has no semantic fallback
    """
    tokens = word_tokenize(text.lower())
    return [
        _stemmer.stem(t)
        for t in tokens
        if t.isalpha() and t not in _stop_words
    ]


# BM25 index is built lazily and cached in module scope
_bm25_index: BM25Okapi | None = None
_bm25_corpus: list[dict] | None = None


def _get_bm25_index() -> tuple[BM25Okapi, list[dict]]:
    """Build (or return cached) BM25 index over all G codes."""
    global _bm25_index, _bm25_corpus
    if _bm25_index is not None:
        return _bm25_index, _bm25_corpus

    codes = _load_g_codes()
    tokenized = [_preprocess(code["long_description"]) for code in codes]
    _bm25_index = BM25Okapi(tokenized)
    _bm25_corpus = codes
    return _bm25_index, _bm25_corpus


def retrieve_candidates_bm25(note_text: str, k: int = 10) -> list[dict]:
    """
    Sparse retrieval: top-k G codes via BM25 keyword search.

    Preprocessing pipeline applied to both the corpus (at index time) and
    the query: tokenize → lowercase → stopword removal → Porter stemming.

    Returns a list of dicts: icd_code, short_description, long_description,
    cluster, score (BM25 score, higher = better).
    """
    bm25, corpus = _get_bm25_index()
    query_tokens = _preprocess(note_text)
    scores = bm25.get_scores(query_tokens)

    # Pair each code with its score and take top-k
    indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]

    results = []
    for idx, score in indexed:
        code = corpus[idx]
        cluster_result = _cluster_for_code(code["icd_code"])
        results.append({
            "icd_code": code["icd_code"],
            "short_description": code["short_description"],
            "long_description": code["long_description"],
            "cluster": cluster_result[0] if cluster_result else "",
            "score": float(score),
        })
    return results


# ---------------------------------------------------------------------------
# Prefix expansion: widen candidates to all codes under the dominant prefix
# ---------------------------------------------------------------------------

from collections import Counter


def _dominant_prefix(candidates: list[dict], prefix_length: int = 4) -> str:
    """
    Find the most common ICD-10 prefix among retrieved candidates.

    Dots are stripped before taking the prefix so that e.g. "G40.309"
    becomes "G403" (length-4), matching all G40.3xx codes.

    Args:
        candidates: list of candidate dicts with an 'icd_code' key.
        prefix_length: number of dot-stripped characters to use (default 4).

    Returns:
        The dominant prefix string, e.g. "G403".
    """
    prefixes = [c["icd_code"].replace(".", "")[:prefix_length] for c in candidates]
    return Counter(prefixes).most_common(1)[0][0]


def expand_candidates_by_prefix(
    candidates: list[dict],
    prefix_length: int = 4,
) -> list[dict]:
    """
    Expand retrieval results to every code that shares the dominant prefix.

    Pipeline:
      1. Compute the dominant prefix from the top-k retrieval results.
      2. Load all G codes from CSV.
      3. Return every code whose dot-stripped icd_code starts with that prefix,
         formatted as candidate dicts (same schema as retrieve_candidates output).

    This ensures the LLM reranker sees the full specificity ladder
    (e.g. all G40.3xx sub-codes) rather than only the top-k hits.

    Args:
        candidates: top-k retrieval results from retrieve_candidates[_bm25].
        prefix_length: passed through to _dominant_prefix (default 4).

    Returns:
        List of candidate dicts for the expanded code set.
    """
    if not candidates:
        return candidates

    prefix = _dominant_prefix(candidates[:3], prefix_length)
    all_codes = _load_g_codes()

    # Start with the original top-k results, keyed by icd_code to avoid duplicates
    # Filter out non-billable codes from the original candidates too
    seen = {c["icd_code"] for c in candidates}
    expanded = [c for c in candidates if c.get("valid_for_transaction", "1") != "0"]

    for code in all_codes:
        if code["icd_code"] in seen:
            continue
        if code["valid_for_transaction"] == "0":
            continue
        if code["icd_code"].replace(".", "").startswith(prefix):
            cluster_result = _cluster_for_code(code["icd_code"])
            expanded.append({
                "icd_code": code["icd_code"],
                "short_description": code["short_description"],
                "long_description": code["long_description"],
                "cluster": cluster_result[0] if cluster_result else "",
                "score": None,  # no retrieval score — expanded from prefix
            })
    return expanded


# ---------------------------------------------------------------------------
# LLM Reranker
# ---------------------------------------------------------------------------

_ZERO_SHOT_PROMPT = """You are a medical coder. Given a clinical note and candidate ICD-10 codes, \
select the single most appropriate code.

Rules:
- Negated conditions → no code
- Resolved conditions → no code
- Family history → no code
- Pre-existing conditions showing NEW PROGRESSION or NEW FEATURES → assign code
- Prioritize the most clinically significant new or newly changed diagnosis
- Only active, current diagnoses receive a code

Note: {note}
Candidates: {candidates}

Return JSON only: {{"code": "G40309", "reasoning": "..."}}"}
If no code applies, return: {{"code": null, "reasoning": "..."}}"""

_ONE_SHOT_PROMPT = """You are a medical coder. Given a clinical note and candidate ICD-10 codes, \
select the single most appropriate code.

Rules:
- Negated conditions → no code
- Resolved conditions → no code
- Family history → no code
- Pre-existing conditions showing NEW PROGRESSION or NEW FEATURES → assign code
- Prioritize the most clinically significant new or newly changed diagnosis
- Only active, current diagnoses receive a code

Example:
Note: "72-year-old with 3-year Parkinson's history. Resting tremor left hand, \
cogwheel rigidity, bradykinesia. No new symptoms. On carbidopa-levodopa with good response."
Candidates: [G20A1 (Parkinson's disease without dyskinesia, without motor fluctuations), \
G20A2 (Parkinson's disease without dyskinesia, with motor fluctuations), \
G20B1 (Parkinson's disease with dyskinesia, without motor fluctuations), \
G25.1 (Drug-induced tremor)]
Output: {{"code": "G20A1", "reasoning": "Active Parkinson's confirmed on exam with resting tremor \
and rigidity; no dyskinesia, no fluctuations documented; on levodopa with good response."}}

Now do the same for:
Note: {note}
Candidates: {candidates}

Return JSON only: {{"code": "G40309", "reasoning": "..."}}
If no code applies, return: {{"code": null, "reasoning": "..."}}"""

_THREE_SHOT_PROMPT = """You are a medical coder. Given a clinical note and candidate ICD-10 codes, \
select the single most appropriate code.

Rules:
- Negated conditions → no code
- Resolved conditions → no code
- Family history → no code
- Pre-existing conditions showing NEW PROGRESSION or NEW FEATURES → assign code
- Prioritize the most clinically significant new or newly changed diagnosis
- Only active, current diagnoses receive a code

Example 1 — active diagnosis → code assigned:
Note: "58-year-old presents with right-hand numbness and tingling for 3 months. \
Positive Tinel's sign at the wrist. EMG confirms median nerve compression."
Candidates: [G56.01 (Carpal tunnel syndrome, right upper limb), \
G56.11 (Other lesions of median nerve, right upper limb), \
G54.2 (Cervical root disorders), G57.31 (Lesion of lateral popliteal nerve, right lower limb)]
Output: {{"code": "G56.01", "reasoning": "Active carpal tunnel syndrome confirmed by positive \
Tinel's and EMG; right-sided; no mention of resolution or prior history."}}

Example 2 — negated condition → no code:
Note: "Patient denies seizures. EEG normal. No history of epilepsy. Presenting for \
routine headache follow-up, managed with ibuprofen."
Candidates: [G40.909 (Epilepsy, unspecified), G43.909 (Migraine, unspecified), \
G43.001 (Migraine without aura, not intractable), G44.309 (Post-traumatic headache)]
Output: {{"code": "G43.909", "reasoning": "Active headache is the presenting complaint; \
epilepsy explicitly denied; G43.909 covers the unspecified migraine being managed."}}

Example 3 — resolved condition → no code:
Note: "History of bacterial meningitis at age 12, fully resolved. No sequelae. \
Today's visit for annual neurological wellness check. No active neurological complaints."
Candidates: [G00.9 (Bacterial meningitis, unspecified), G03.9 (Meningitis, unspecified), \
G09 (Sequelae of inflammatory diseases of central nervous system)]
Output: {{"code": null, "reasoning": "Meningitis is historical and fully resolved with no \
sequelae; no active G-code applies; personal history would be captured with a Z code."}}

Now do the same for:
Note: {note}
Candidates: {candidates}

Return JSON only: {{"code": "G40309", "reasoning": "..."}}
If no code applies, return: {{"code": null, "reasoning": "..."}}"""


def _format_candidates(candidates: list[dict]) -> str:
    """Format candidate list as a readable string for LLM prompts."""
    return "[" + ", ".join(
        f"{c['icd_code']} ({c['short_description']})" for c in candidates
    ) + "]"


def rerank_candidates(
    note_text: str,
    candidates: list[dict],
    prompt_variant: str = "zero_shot",
) -> dict:
    """
    Use an LLM to select the single best ICD-10 code from retrieved candidates.

    Args:
        note_text: Raw clinical note text.
        candidates: List of candidate dicts from retrieve_candidates or retrieve_candidates_bm25.
        prompt_variant: One of "zero_shot", "one_shot", "three_shot".

    Returns:
        Dict with keys:
          - code: selected ICD-10 code string, or None if no code applies
          - reasoning: LLM's justification
          - prompt_variant: echoed back for traceability
          - candidates_in: number of candidates passed in
    """
    _PROMPTS = {
        "zero_shot": _ZERO_SHOT_PROMPT,
        "one_shot": _ONE_SHOT_PROMPT,
        "three_shot": _THREE_SHOT_PROMPT,
    }
    if prompt_variant not in _PROMPTS:
        raise ValueError(f"Unknown prompt_variant: {prompt_variant!r}. Choose from {list(_PROMPTS)}")

    prompt = _PROMPTS[prompt_variant].format(
        note=note_text,
        candidates=_format_candidates(candidates),
    )

    response = _get_openai_client().chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    parsed = json.loads(response.choices[0].message.content)

    return {
        "code": parsed.get("code"),
        "reasoning": parsed.get("reasoning", ""),
        "prompt_variant": prompt_variant,
        "candidates_in": len(candidates),
    }
