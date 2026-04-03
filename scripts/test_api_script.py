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
    pass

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
    pass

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
    pass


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
