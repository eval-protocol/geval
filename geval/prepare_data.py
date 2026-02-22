import argparse
import json
import urllib.request
from pathlib import Path

SUMMEVAL_SOURCE_URL = "https://raw.githubusercontent.com/nlpyang/geval/main/data/summeval.json"


def to_row(item: dict) -> dict:
    return {
        "id": f"{item['doc_id']}::{item['system_id']}",
        "messages": [
            {"role": "user", "content": f"Summarize the following news article.\n\n{item['source']}"},
            {"role": "assistant", "content": item["system_output"]},
        ],
        "ground_truth": item.get("reference"),
        "input_metadata": {
            "summeval": {
                "doc_id": item.get("doc_id"),
                "system_id": item.get("system_id"),
                "human_scores": item.get("scores", {}),
            }
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, default=SUMMEVAL_SOURCE_URL)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("data/summeval_sample_100.jsonl"))
    args = parser.parse_args()

    with urllib.request.urlopen(args.url) as response:
        raw = response.read().decode("utf-8")
    data = json.loads(raw)

    rows = [to_row(item) for item in data[: max(0, args.limit)]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
