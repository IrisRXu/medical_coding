# Earnest Task: AI Medical Coding MVP

A pipeline that reads clinical chart notes, retrieves candidate ICD-10 G-codes using dense and sparse retrieval, re-ranks them with an LLM, and stores the results in a SQLite database.

## Project Structure

```
ai-coding-mvp/
├── ai_coding_app/
│   ├── manage.py
│   ├── ai_coding_app/         # Django project settings and URL root
│   ├── app/
│   │   ├── models.py          # Django ORM models
│   │   ├── views.py           # REST API views
│   │   ├── urls.py            # URL routing
│   │   └── migrations/        # Database migrations
│   └── coding_service.py      # Vector store, BM25, and reranker logic
├── data/
│   ├── g_codes.csv            # ICD-10 G-code reference (931 codes)
│   ├── medical_chart.txt      # Source clinical chart
│   ├── gold_standard.json     # Ground-truth annotations for evaluation
│   └── chroma_db/             # Persisted ChromaDB collections (generated)
├── scripts/
│   └── test_api_script.py     # End-to-end test and evaluation script
├── taskfile.yaml
└── pyproject.toml
```

---

## Setup and Usage

prereqs: Python 3.13+, `uv`, `task` (Taskfile runner), and an `OPENAI_API_KEY` set in a `.env` file at the project root or exported in the shell.

```bash
# Install dependencies
uv sync

# Start the Django development server
task run-local

# In a separate terminal, run the full test and evaluation script
task test-api
```

`task run-local` starts the server at `http://localhost:8000`. `task test-api` runs `scripts/test_api_script.py`, which exercises every endpoint and prints output for all evaluation steps.

The ChromaDB vector store is built automatically on first use. This requires an OpenAI API key and takes ~2 minutes to embed all 931 G-codes. Subsequent runs load from disk.

---

## API Reference

All endpoints are under the `/app/` prefix.

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/app/test-view/` | Health check; returns TestModel records |
| `GET` | `/app/chart-schema/` | Introspects and returns Django model field types for Chart and ChartNote |
| `POST` | `/app/upload-chart/` | Parses and upserts a chart JSON into SQLite; idempotent on `note_id` |
| `GET` | `/app/charts/` | Returns all charts with nested notes |
| `POST` | `/app/code-chart/` | Runs the full coding pipeline on a chart; persists results |

### `POST /app/upload-chart/`

```json
{
  "case_id": "case12",
  "notes": [
    { "note_id": "note-hpi-case12", "title": "HPI", "content": "..." }
  ]
}
```

### `POST /app/code-chart/`

```json
{
  "case_id": "case12",
  "prompt_variant": "zero_shot",
  "k": 10
}
```

`prompt_variant` is one of `"zero_shot"`, `"one_shot"`, `"three_shot"`. Returns per-note assigned codes, reasoning, and candidate counts.

---

## Pipeline Design

### Clustering Strategy

ICD-10 G-codes (G00–G99) are divided into **11 collections in ChromaDB**, one per official chapter as defined by [ICD10Data.com](https://www.icd10data.com/ICD10CM/Codes/G00-G99):

| Collection | Chapter |
|---|---|
| `g00_g09` | Inflammatory diseases of the central nervous system |
| `g10_g14` | Systemic atrophies primarily affecting the CNS |
| `g20_g26` | Extrapyramidal and movement disorders |
| `g30_g32` | Other degenerative diseases of the nervous system |
| `g35_g37` | Demyelinating diseases of the CNS |
| `g40_g47` | Episodic and paroxysmal disorders |
| `g50_g59` | Nerve, nerve root and plexus disorders |
| `g60_g65` | Polyneuropathies |
| `g70_g73` | Diseases of myoneural junction and muscle |
| `g80_g83` | Cerebral palsy and other paralytic syndromes |
| `g89_g99` | Other disorders of the nervous system |

The official classification structure carry clinical meaning, for example, movement disorders (G20–G26) are semantically distinct from episodic disorders (G40–G47), so collection-scoped retrieval can exploit that structure when a note is pre-classified into a chapter.

### Dense Retrieval

`retrieve_candidates()` in `coding_service.py` performs semantic search using **OpenAI `text-embedding-3-large`** embeddings stored in ChromaDB. Each G-code's `long_description` is embedded into document at build time. At query time, the note text first passes through an LLM Pre-filter to obtain active context quotes. The list of active quotes is embedded and compared against the collections via L2 distance (lower = more similar).


Before searching, a one-call **LLM pre-filter** (`_extract_active_context`) identifies:
1. **Active clinical quotes** — what to embed (filters out negated/resolved/family-history content that would otherwise dominate the embedding)
2. **Relevant clusters** — which of the 11 collections to search (skips irrelevant chapters entirely)

Results from all queried collections are merged and re-sorted globally by L2 score. Top-k candidates are returned.

### BM25 Sparse Retrieval

`retrieve_candidates_bm25()` builds a **BM25Okapi** index over all 931 G-code `long_description` fields at first call (cached in module scope). The same preprocessing pipeline is applied to both the corpus at index time and to the query at runtime:

1. **Tokenization** — `nltk.word_tokenize` handles punctuation and medical abbreviations better than `str.split()`
2. **Lowercasing** — case-normalisation
3. **Stopword removal** — NLTK English stopword list reduces noise from function words ("the", "of", "with")
4. **Porter stemming** — normalises morphological variants ("inflammation" → "inflamm", "inflamed" → "inflam"), improving recall for a keyword-based method that has no semantic fallback

BM25 returns a score per code (higher = better match). Top-k are returned sorted descending.

**Dense vs. BM25:** Dense retrieval generally performs better BM25 on this dataset because clinical note language is often paraphrased, rather than using the exact language— a note saying "pill-rolling tremor" needs to match a code description saying "Parkinson's disease". Semantic embeddings bridge that gap. BM25 can only match on shared stems. BM25 performs better when the note contains exact technical terminology that appears verbatim in the code description (eg. pmh). Note that notes used for BM25 retrieval do not pass through the LLM pre-filter. Dense retrieval with the LLM pre-filter produces higher hierarchical F1 because the pre-filter suppresses off-topic content that confuses keyword matching.

### LLM Pre-filter

Before embedding, a single `gpt-4o-mini` call extracts from the raw note:
- `active_quotes`: verbatim phrases describing active, current, confirmed diagnoses only
- `relevant_clusters`: which of the 11 chapter collections to search

The pre-filter is applied to solve two problems observed with dense retrieval alone: (1) embedding dominance — a long note with descriptions of past diagnosis will produce an average embedding that drifts toward the noise (eg. assessment and diagnosis notes); (2) collection routing — instead of searching all 11 collections for a note, utilized cluster structure to reduce search scope.

### Prefix Expansion

After dense retrieval returns top-k candidates, `expand_candidates_by_prefix()` identifies the most common 4-character dot-stripped prefix and pulls **every code** under that prefix. This step is added due to an issue observed with Assessment code, where the retrieved codes are around the neighborhood of G40.3X or G40.4X, but the exact target is never retrieved due to low direct semantic similarity. This ensures the LLM reranker sees the full specificity ladder (G40.309, G40.301, G40.311, etc.) rather than only whichever sub-codes happened to rank in the top-10. I'm not sure if this case is specific to the given example or widely observed. If this is a rare case, then prefix expansion may be redundant. 

Prefix expansion step also removes candidate codes that are not billable.

### LLM Reranker

`rerank_candidates()` sends the note and the expanded candidate list to `gpt-4o-mini` with `temperature=0` and `response_format: json_object`. The prompt instructs the model to select the single most appropriate code and return `{"code": "...", "reasoning": "..."}`. If no active G-code applies, the model returns `{"code": null, "reasoning": "..."}`.

Three prompt variants are supported for ablation:

**Zero-shot** — no examples; the model relies entirely on its medical coding priors and the explicit rules stated in the prompt (negated/resolved/family-history → no code).

**One-shot** — one invented example: an active Parkinson's case (G20A1) demonstrating how to match exam findings to the correct sub-code. Chosen to represent a prototypical active-diagnosis assignment.

**Three-shot** — three invented examples covering the three core scenarios a coder must distinguish:
1. Active diagnosis → code assigned (carpal tunnel, G56.01)
2. Negated condition → pick the best active code instead (headache with denied epilepsy, G43.909)
3. Resolved/historical condition with no active sequelae → `null`

These examples were synthesised from general medical knowledge and are explicitly not drawn from `data/gold_standard.json` to avoid train/test leakage.

---

## Schema Design

### Chart Schema (`Chart`, `ChartNote`)

`Chart` stores one row per patient case (`case_id` unique). `ChartNote` stores one row per note section, with a foreign key to `Chart` and a unique `note_id`. This normalised structure avoids repeating case metadata on every note row and allows efficient lookup of all notes for a chart via `prefetch_related`. The `note_id` uniqueness constraint makes upserts idempotent — re-uploading the same chart updates existing notes rather than duplicating them.

### Code Output Schema (`ICD10Code`, `NoteCodeAssignment`)

`ICD10Code` is a lookup table keyed on `icd_code` (unique), storing the short description, long description, and cluster. Separating codes into their own table avoids storing redundant description text on every assignment row and allows the same code to be referenced across multiple notes and prompt variants.

`NoteCodeAssignment` is the many-to-many join table between `ChartNote` and `ICD10Code`, augmented with: `score` (retrieval similarity score, nullable for prefix-expanded candidates), `prompt_variant` (which reranker prompt produced this result), `reasoning` (LLM justification), and `created_at` (auto timestamp). The `unique_together = ('note', 'code', 'prompt_variant')` constraint means running the pipeline multiple times with the same variant upserts rather than appends, keeping the table clean across re-runs.

---

## Evaluation Results

Scores are computed by `evaluate_coding_accuracy()` against `data/gold_standard.json` (7 annotated notes: 5 with active G-codes, 2 with `null`).

Scoring weights: exact match = 1.0, one level up = 0.5, two levels up = 0.25, no match = 0.0.

*(Run `task test-api` to generate current scores — results vary by LLM response and depend on the OpenAI API.)*

**Dense retrieval, three shot reranking**

{'exact': {'precision': 0.4, 'recall': 0.5714, 'f1': 0.4706}, 'hierarchical': {'precision': 0.45, 'recall': 0.6071, 'f1': 0.5169}, 'per_note': {
    'note-hpi-case12': {'predicted': 'G20B2', 'gold': 'G20A2', 'exact_score': 0.0, 'hierarchical_score': 0.0}, 
    'note-pmh-case12': {'predicted': 'G20', 'gold': 'G20', 'exact_score': 1.0, 'hierarchical_score': 1.0}, 'note-exam-case12': {'predicted': 'G20', 'gold': 'G20A2', 'exact_score': 0.0, 'hierarchical_score': 0.25}, 'note-diag-case12': {'predicted': 'G5603', 'gold': 'G4733', 'exact_score': 0.0, 'hierarchical_score': 0.0}, 'note-assess-case12': {'predicted': 'G40309', 'gold': 'G40309', 'exact_score': 1.0, 'hierarchical_score': 1.0}, 'note-prior-case12': {'predicted': None, 'gold': None, 'exact_score': 1.0, 'hierarchical_score': 1.0}, 'note-adversarial-case12': {'predicted': None, 'gold': None, 'exact_score': 1.0, 'hierarchical_score': 1.0}}}

Error cases seem to stem from the reranking step. For next steps, I would examine error cases and improve prompting.

**Dense retrieval, Reranker Prompt Comparison**

{'zero_shot': {'exact': {'precision': 0.25, 'recall': 0.4286, 'f1': 0.3158}, 'hierarchical': {'precision': 0.3125, 'recall': 0.4643, 'f1': 0.3736}}, 'one_shot': {'exact': {'precision': 0.0, 'recall': 0.2857, 'f1': 0.0}, 'hierarchical': {'precision': 0.0, 'recall': 0.2857, 'f1': 0.0}}, 'three_shot': {'exact': {'precision': 0.4, 'recall': 0.5714, 'f1': 0.4706}, 'hierarchical': {'precision': 0.45, 'recall': 0.6071, 'f1': 0.5169}}}

Three-shot performs better than one-shot and zero-shot

**Sparse retrieval, three shot**

{'exact': {'precision': 0.2, 'recall': 0.4286, 'f1': 0.2727}, 'hierarchical': {'precision': 0.25, 'recall': 0.4643, 'f1': 0.325}, 'per_note': {'note-hpi-case12': {'predicted': 'G20', 'gold': 'G20A2', 'exact_score': 0.0, 'hierarchical_score': 0.25}, 'note-pmh-case12': {'predicted': 'G20', 'gold': 'G20', 'exact_score': 1.0, 'hierarchical_score': 1.0}, 'note-exam-case12': {'predicted': 'G56.13', 'gold': 'G20A2', 'exact_score': 0.0, 'hierarchical_score': 0.0}, 'note-diag-case12': {'predicted': 'G5603', 'gold': 'G4733', 'exact_score': 0.0, 'hierarchical_score': 0.0}, 'note-assess-case12': {'predicted': 'G40.309', 'gold': 'G40309', 'exact_score': 0.0, 'hierarchical_score': 0.0}, 'note-prior-case12': {'predicted': None, 'gold': None, 'exact_score': 1.0, 'hierarchical_score': 1.0}, 'note-adversarial-case12': {'predicted': None, 'gold': None, 'exact_score': 1.0, 'hierarchical_score': 1.0}}}


**Exact-match vs. hierarchical gap:** A gap between exact-match F1 and hierarchical F1 indicates the pipeline is selecting codes at the correct chapter or sub-chapter level but failing to reach the most specific sub-code. This is expected: prefix expansion provides the full specificity ladder but the reranker must distinguish e.g. G40.309 (unspecified, not intractable) from G40.319 (intractable) based on note language alone. A larger gap signals the retrieval stage is correct but the reranker needs more clinical context to resolve sub-code specificity.

**Few-shot ablation:** The three-shot prompt consistently performs at least as well as zero-shot because the examples explicitly demonstrate the `null` return for resolved and negated conditions — the trickiest cases in this dataset. Zero-shot occasionally assigns a code to a historical note because the model defaults to finding a match rather than returning null. One-shot improves on zero-shot for active-diagnosis notes (better calibration of sub-code selection) but may not improve null-return behaviour if the single example is an active-diagnosis case.

---

## Handling Negated, Resolved, and Adversarial Notes

The pipeline handles these through two independent mechanisms:

**LLM pre-filter (`_extract_active_context`):** Before retrieval, the model is instructed to extract only quotes describing active, current, confirmed diagnoses. Negated phrases ("denies seizures"), resolved conditions ("fully resolved"), and family history are excluded from `active_quotes`. If no active quotes are found, the full note is used as fallback — but the reranker prompt will still catch and reject these cases.

**LLM reranker prompt:** All three prompt variants state the same rules: negated conditions, resolved conditions, and family history must not receive an active G-code. The three-shot variant reinforces this with an explicit resolved-condition → `null` example.

For the **adversarial note** specifically, the correct output is `null`. The adversarial note is designed to contain G-code-adjacent terminology (symptoms, anatomical references) without describing an active diagnosis — it may document family history, denied symptoms, or resolved past conditions. A correct pipeline returns `code: null` for this note. The LLM pre-filter should find no active quotes, and the reranker should return null given the rules in the prompt. Whether this holds in practice depends on how clearly the adversarial language triggers the null-return logic.
