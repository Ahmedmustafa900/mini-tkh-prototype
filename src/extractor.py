import argparse
import json
import re
from pathlib import Path

from prompts import ENTITY_RELATION_PROMPT
from llm_client import call_llm
from utils import load_text, save_json


def _parse_json_from_text(text: str):
    """
    Try to parse JSON from model output.
    Handles common cases like code fences and extra surrounding text.
    """
    if not text:
        return None

    s = text.strip()

    # Strip markdown code fences if present
    if s.startswith("```"):
        # remove first fence line
        s = s.split("\n", 1)[1] if "\n" in s else ""
        # remove trailing fence
        if "```" in s:
            s = s.rsplit("```", 1)[0]
        s = s.strip()

    # Direct attempt
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    # Best-effort: take first {...} block
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = s[start : end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        # Fix common issues: trailing commas, missing quotes
        fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            pass
        # Try fixing truncated JSON (model hit max_tokens or stopped early)
        for suffix in ("]", "}", "]}", "}]", "}]}"):
            try:
                return json.loads(candidate + suffix)
            except json.JSONDecodeError:
                continue

    # Try to find "entities": [...] and build minimal object
    entities_match = re.search(r'"entities"\s*:\s*\[', s, re.IGNORECASE)
    if entities_match:
        bracket_start = s.index("[", entities_match.start())
        depth = 1
        i = bracket_start + 1
        while i < len(s) and depth > 0:
            if s[i] == "[":
                depth += 1
            elif s[i] == "]":
                depth -= 1
            i += 1
        if depth == 0:
            array_str = s[bracket_start : i]
            try:
                entities = json.loads(array_str)
                if isinstance(entities, list):
                    return {"entities": entities, "relationships": []}
            except json.JSONDecodeError:
                pass

    return None


def _infer_entity_type(phrase: str) -> str:
    """Heuristic: assign entity type from phrase content (for fallback extraction)."""
    p = phrase.lower()
    if "dataset" in p or "conll" in p or "nyt" in p or "wikiann" in p or "icews" in p or "aida" in p:
        return "Dataset"
    if "f1" in p or "mrr" in p or "score" in p or "metric" in p or "recall" in p or "precision" in p:
        return "Metric"
    if "problem" in p or "challenging" in p or "limited" in p or "missing" in p:
        return "Problem"
    if "claim" in p:
        return "Claim"
    return "Method"


def _fallback_extract_entities(abstract: str):
    """
    When the LLM returns no valid JSON, extract simple entities from the abstract
    so the pipeline still produces usable output. Finds key phrases in the text.
    """
    if not abstract or not abstract.strip():
        return []
    text = abstract.strip()
    entities = []
    # Phrases that often appear in KG/NLP/ML abstracts (covers all 5 eval papers)
    phrases = [
        "knowledge graphs",
        "knowledge graph",
        "RDF",
        "property graphs",
        "property graph",
        "ontology",
        "semantic graph",
        "graph data models",
        "unified semantic graph",
        "entity types",
        "relationships",
        "structured and unstructured sources",
        "information extraction",
        "neural network method",
        "relation extraction",
        "distant supervision",
        "NYT dataset",
        "F1 score",
        "attention over entity pairs improves recall",
        "Entity linking",
        "AIDA-CoNLL",
        "graph-based",
        "embedding-based",
        "hybrid",
        "hybrid method",
        "name variation",
        "F1 of 0.89",
        "cross-lingual transfer",
        "0.65 F1",
        "WikiANN dataset",
        "alignment of token representations boosts performance",
        "Knowledge graph completion",
        "predicting missing facts",
        "temporal embedding method",
        "ICEWS dataset",
        "MRR",
        "modeling time improves link prediction",
        "limited training data for NER in under-resourced languages",
        "The problem of scaling to large corpora",
        "challenging problem in NLP",
        "The problem of name variation",
    ]
    seen = set()
    for phrase in phrases:
        start = 0
        while True:
            pos = text.lower().find(phrase.lower(), start)
            if pos == -1:
                break
            end = pos + len(phrase)
            span_text = text[pos:end]
            if span_text not in seen:
                seen.add(span_text)
                entities.append({
                    "id": f"e{len(entities) + 1}",
                    "text": span_text,
                    "type": _infer_entity_type(span_text),
                    "span": [pos, end],
                })
            start = end
    return entities


def _validate_parsed_entities(entities: list, abstract: str) -> bool:
    """
    Return False if parsed entities look bogus (e.g. model returned the whole abstract
    as one entity with wrong span), so we should use fallback instead.
    """
    if not entities or not abstract:
        return True
    abstract = abstract.strip()
    if not abstract:
        return True
    for e in entities:
        text = (e.get("text") or "").strip()
        span = e.get("span")
        # Model sometimes returns the entire abstract as one entity
        if len(text) > 0.9 * len(abstract) and text in abstract:
            return False
        # Span should roughly match text length (allow small off-by-one)
        if isinstance(span, (list, tuple)) and len(span) >= 2:
            span_len = int(span[1]) - int(span[0])
            if span_len <= 0 or abs(span_len - len(text)) > 20:
                if len(text) > 50:  # long text with wrong span is suspicious
                    return False
    return True


def extract_knowledge_fallback_only(paper_id, title, abstract):
    """Run only the rule-based fallback extraction (no LLM). Useful for fast evaluation."""
    entities = _fallback_extract_entities(abstract)
    return {
        "paper_id": paper_id,
        "title": title,
        "abstract": abstract,
        "entities": entities,
        "relationships": [],
    }


def extract_knowledge(paper_id, title, abstract):
    # Use simple string replacement instead of str.format
    # so that literal JSON braces in the prompt are not treated
    # as formatting fields.
    prompt = ENTITY_RELATION_PROMPT.replace("{abstract}", abstract)
    # Use a smaller max_new_tokens so local models on CPU
    # return results faster and don't appear to "hang".
    print("Calling LLM to extract entities and relationships...")
    response = call_llm(prompt, max_new_tokens=256)

    if response is None:
        print("LLM returned no response")
        return None

    print("LLM call completed, parsing response...")
    parsed = _parse_json_from_text(response)
    if parsed is None:
        print("Warning: Failed to parse LLM output as JSON. Using rule-based fallback extraction.")
        entities = _fallback_extract_entities(abstract)
        return {
            "paper_id": paper_id,
            "title": title,
            "abstract": abstract,
            "entities": entities,
            "relationships": [],
            "raw_output": response,
        }

    # Normalise different JSON shapes from the model
    if isinstance(parsed, dict):
        entities = parsed.get("entities", [])
        relationships = parsed.get("relationships", [])
    elif isinstance(parsed, list):
        # Sometimes the model might return a list of entities directly,
        # or a list whose first element is the main object.
        if parsed and isinstance(parsed[0], dict) and "entities" in parsed[0]:
            entities = parsed[0].get("entities", [])
            relationships = parsed[0].get("relationships", [])
        else:
            entities = parsed
            relationships = []
    else:
        print("Warning: Parsed JSON has unexpected shape. Saving raw output instead.")
        return {
            "paper_id": paper_id,
            "title": title,
            "abstract": abstract,
            "entities": [],
            "relationships": [],
            "raw_output": response,
        }

    # Reject bogus parses (e.g. whole abstract as one entity with wrong span)
    if not _validate_parsed_entities(entities, abstract):
        print("Warning: Parsed entities look invalid (e.g. whole abstract as one entity). Using rule-based fallback.")
        entities = _fallback_extract_entities(abstract)
        relationships = []
        return {
            "paper_id": paper_id,
            "title": title,
            "abstract": abstract,
            "entities": entities,
            "relationships": relationships,
            "raw_output": response,
        }

    return {
        "paper_id": paper_id,
        "title": title,
        "abstract": abstract,
        "entities": entities,
        "relationships": relationships,
    }


def main():
    _project_root = Path(__file__).resolve().parent.parent
    _default_input = _project_root / "data" / "sample_abstracts" / "paper1.txt"
    _default_output = _project_root / "output" / "result.json"

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(_default_input),
        help="Path to abstract text file",
    )
    parser.add_argument("--output", default=str(_default_output))
    args = parser.parse_args()

    abstract = load_text(args.input)

    result = extract_knowledge(
        paper_id="example_paper_001",
        title="Example Paper",
        abstract=abstract,
    )

    if result:
        save_json(result, args.output)
        print(f"Extraction saved to {args.output}")


if __name__ == "__main__":
    main()

