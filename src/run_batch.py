"""
Run the extractor on all annotated abstracts and save predictions for evaluation.
Use --fallback-only to skip the LLM and use only rule-based extraction (fast).
"""
import argparse
import json
from pathlib import Path

from utils import load_text, save_json


def main():
    project_root = Path(__file__).resolve().parent.parent
    annotated_path = project_root / "data" / "annotated" / "ground_truth.json"
    output_dir = project_root / "output" / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--fallback-only", action="store_true", help="Skip LLM, use only rule-based extraction (fast)")
    args = parser.parse_args()

    if args.fallback_only:
        from extractor import extract_knowledge_fallback_only
        extract_fn = extract_knowledge_fallback_only
    else:
        from extractor import extract_knowledge
        extract_fn = extract_knowledge

    with open(annotated_path, "r", encoding="utf-8") as f:
        gold_list = json.load(f)
    all_predictions = []
    for item in gold_list:
        paper_id = item["paper_id"]
        title = item["title"]
        abstract = item["abstract"]
        print(f"Running extractor on {paper_id}...")
        result = extract_fn(paper_id=paper_id, title=title, abstract=abstract)
        if result:
            pred_path = output_dir / f"{paper_id}.json"
            save_json(result, pred_path)
            all_predictions.append(result)
            print(f"  Saved to {pred_path}")

    # Also save a single combined predictions file for evaluation
    combined_path = output_dir / "all_predictions.json"
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=2)
    print(f"Combined predictions saved to {combined_path}")


if __name__ == "__main__":
    main()
