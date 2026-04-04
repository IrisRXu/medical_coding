#### #! DO NOT MODIFY THIS CODE #! ####

import requests

API_BASE_URL = "http://localhost:8000"

def test_api() -> dict:
    """
    Test the API by making a GET request to the test-view endpoint.

    :return: The JSON response from the test-view endpoint.
    :rtype: dict
    """
    response = requests.get(f"{API_BASE_URL}/app/test-view/")
    return response.json()


#### #! END OF DO NOT MODIFY THIS CODE #! ####

# Build your script here.

import json as _json

def _load_gold_standard() -> tuple[dict, dict, dict]:
    """
    Load and normalize the gold standard file.

    Returns:
        gold: raw parsed JSON
        scoring: the scoring weights dict
        normalized_annotations: note_id → {exact, hierarchy} with dots removed
    """
    with open("data/gold_standard.json") as f:
        gold = _json.load(f)

    def _norm(code):
        return code.replace(".", "") if code else code

    normalized_annotations = {
        note_id: {
            "exact": _norm(ann["exact"]),
            "hierarchy": [_norm(c) for c in ann["hierarchy"]],
        }
        for note_id, ann in gold["annotations"].items()
    }
    return gold, gold["scoring"], normalized_annotations


def _score_predictions(predictions: dict, scoring: dict, normalized_annotations: dict) -> dict:
    """
    Score a note_id → predicted_code map against normalized gold annotations.

    Returns a dict with 'exact' and 'hierarchical' each containing
    precision, recall, f1, and per_note details.
    """
    def _hierarchical(predicted, annotation):
        gold_exact = annotation["exact"]
        hierarchy = annotation["hierarchy"]
        if gold_exact is None:
            return 1.0 if not predicted else 0.0
        if not predicted:
            return 0.0
        if predicted == gold_exact:
            return scoring["exact_match"]
        if predicted in hierarchy:
            pos = hierarchy.index(predicted)
            if pos == 1:
                return scoring["one_level_up"]
            if pos == 2:
                return scoring["two_levels_up"]
        return scoring["no_match"]

    def _exact(predicted, annotation):
        gold_exact = annotation["exact"]
        if gold_exact is None:
            return 1.0 if not predicted else 0.0
        return 1.0 if predicted == gold_exact else 0.0

    exact_scores = []
    hier_scores = []
    for note_id, annotation in normalized_annotations.items():
        predicted = predictions.get(note_id)
        exact_scores.append(_exact(predicted, annotation))
        hier_scores.append(_hierarchical(predicted, annotation))

    def _prf(scores):
        n = len(scores)
        recall = sum(scores) / n if n else 0.0
        predicted_notes = [
            s for note_id, s in zip(normalized_annotations.keys(), scores)
            if predictions.get(note_id) is not None
        ]
        precision = sum(predicted_notes) / len(predicted_notes) if predicted_notes else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}

    return {
        "exact": _prf(exact_scores),
        "hierarchical": _prf(hier_scores),
        "per_note": {
            note_id: {
                "predicted": predictions.get(note_id),
                "gold": normalized_annotations[note_id]["exact"],
                "exact_score": exact_scores[i],
                "hierarchical_score": hier_scores[i],
            }
            for i, note_id in enumerate(normalized_annotations.keys())
        },
    }

def get_chart_schema() -> dict:
    """
    Get the chart schema from the API.

    :return: The API response.
    :rtype: dict
    """
    response = requests.get(f"{API_BASE_URL}/app/chart-schema/")
    return response.json()

def transform_chart_to_json() -> dict:
    """
    Transform a chart to a JSON object.

    :return: The JSON object of the chart.
    :rtype: dict
    """
    chart_path = "data/medical_chart.txt"
    with open(chart_path, "r") as f:
        raw = f.read()

    # Split into blocks by blank lines; reassemble into note sections.
    # Each note section starts with an ALL-CAPS title line, followed by
    # "Note ID: <id>", then zero or more content lines.
    lines = raw.splitlines()

    notes = []
    case_id = None
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        # Detect an ALL-CAPS title (non-empty, no lowercase letters)
        if line and line == line.upper() and any(c.isalpha() for c in line):
            title = line
            i += 1

            # Skip blank lines between title and Note ID
            while i < len(lines) and not lines[i].strip():
                i += 1

            # Expect "Note ID: ..."
            if i < len(lines) and lines[i].strip().startswith("Note ID:"):
                note_id = lines[i].strip().split("Note ID:", 1)[1].strip()
                if case_id is None:
                    # Extract case_id from the note_id suffix (e.g. "note-meta-case12" -> "case12")
                    parts = note_id.rsplit("-", 1)
                    if len(parts) == 2:
                        case_id = parts[1]
                i += 1

                # Collect content lines until next ALL-CAPS title or EOF
                content_lines = []
                while i < len(lines):
                    next_line = lines[i].strip()
                    # Stop if we hit another ALL-CAPS title
                    if (next_line and next_line == next_line.upper()
                            and any(c.isalpha() for c in next_line)):
                        break
                    content_lines.append(lines[i].rstrip())
                    i += 1

                content = "\n".join(content_lines).strip()
                notes.append({
                    "note_id": note_id,
                    "title": title,
                    "content": content,
                })
            else:
                # No Note ID line found; skip
                continue
        else:
            i += 1

    return {
        "case_id": case_id,
        "notes": notes,
    }

def upload_chart() -> dict:
    """
    Upload a chart to the API.

    :return: The API response.
    :rtype: dict
    """
    payload = transform_chart_to_json()
    response = requests.post(
        f"{API_BASE_URL}/app/upload-chart/",
        json=payload,
        headers={"Content-Type": "application/json"},
    )
    return response.json()

def list_charts() -> dict:
    """
    List all the charts in the API.

    :return: The API response.
    :rtype: dict
    """
    response = requests.get(f"{API_BASE_URL}/app/charts/")
    return response.json()

def code_chart() -> dict:
    """
    Code a chart using the API.

    :return: The API response.
    :rtype: dict
    """
    response = requests.post(
        f"{API_BASE_URL}/app/code-chart/",
        json={"case_id": "case12", "prompt_variant": "three_shot", "k": 5},
        headers={"Content-Type": "application/json"},
    )
    return response.json()


def evaluate_coding_accuracy() -> dict:
    """
    Evaluate the accuracy of the coding results against the gold standard.

    Computes both exact-match and hierarchical partial-credit scores using the
    scoring weights defined in data/gold_standard.json. For hierarchical scoring,
    a code that matches a parent category of the gold standard receives partial
    credit (e.g., G56.0 when G56.03 is correct scores 0.5).

    :return: A dictionary containing exact and hierarchical precision, recall, and F1 score.
    :rtype: dict
    """
    gold, scoring, normalized_annotations = _load_gold_standard()

    resp = requests.post(
        f"{API_BASE_URL}/app/code-chart/",
        json={"case_id": gold["chart_id"], "prompt_variant": "three_shot", "k": 5},
        headers={"Content-Type": "application/json"},
    )
    if not resp.ok or not resp.text.strip():
        raise RuntimeError(f"code-chart failed [{resp.status_code}]: {resp.text!r}")
    coding_response = resp.json()

    predictions = {
        r["note_id"]: r["assigned_code"]
        for r in coding_response.get("results", [])
    }

    return _score_predictions(predictions, scoring, normalized_annotations)


def compare_reranker_prompts() -> dict:
    """
    Compare the coding accuracy of zero-shot, 1-shot, and 3-shot reranker prompts.

    Each prompt configuration should use the same retrieval results but differ only
    in the number of in-context examples provided to the LLM reranker. The examples
    (note-to-code pairs) for 1-shot and 3-shot must be invented by the implementer
    and must NOT be drawn from data/gold_standard.json.

    :return: A dictionary with keys 'zero_shot', 'one_shot', and 'three_shot',
             each containing precision, recall, and F1 score for that prompt configuration.
    :rtype: dict
    """
    gold, scoring, normalized_annotations = _load_gold_standard()

    # Single endpoint call: retrieval is shared, only reranker prompt varies
    resp = requests.post(
        f"{API_BASE_URL}/app/compare-reranker/",
        json={"case_id": gold["chart_id"], "k": 5},
        headers={"Content-Type": "application/json"},
    )
    if not resp.ok or not resp.text.strip():
        raise RuntimeError(f"compare-reranker failed [{resp.status_code}]: {resp.text!r}")
    compare_response = resp.json()

    results = {}
    for variant in ("zero_shot", "one_shot", "three_shot"):
        predictions = {
            r["note_id"]: r[variant]["assigned_code"]
            for r in compare_response.get("results", [])
        }
        scored = _score_predictions(predictions, scoring, normalized_annotations)
        results[variant] = {
            "exact": scored["exact"],
            "hierarchical": scored["hierarchical"],
        }

    return results


#### #! DO NOT MODIFY THIS CODE #! ####

def build_output() -> str:
    """
    Print the output of the script.
    """

    print("##### OUTPUT GENERATION #####")
    print()

    print("Test Output:")
    print()
    print(test_api())

    print()
    print("--------------------------------")
    print()

    print("1. Chart Schema:")
    print()
    print(get_chart_schema())

    print()
    print("--------------------------------")
    print()

    print("2. Chart to JSON:")
    print()
    print(transform_chart_to_json())

    print()
    print("--------------------------------")
    print()

    print("3. Upload Chart:")
    print()
    print(upload_chart())

    print()
    print("--------------------------------")
    print()

    print("4. List Charts:")
    print()
    print(list_charts())

    print()
    print("--------------------------------")
    print()

    print("5. Code Chart:")
    print()
    print(code_chart())

    print()
    print("--------------------------------")
    print()

    print("6. Coding Accuracy:")
    print()
    print(evaluate_coding_accuracy())

    print()
    print("--------------------------------")
    print()

    print("7. Reranker Prompt Comparison:")
    print()
    print(compare_reranker_prompts())

    print()
    print("--------------------------------")
    print()

    print("##### END OF OUTPUT GENERATION #####")

build_output()

#### #! END OF DO NOT MODIFY THIS CODE #! ####
