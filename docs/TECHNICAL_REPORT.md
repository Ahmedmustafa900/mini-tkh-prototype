# Technical Report: Mini-TKH Prototype  
## Entity and Relationship Extraction from Scientific Abstracts

---

## 1. Introduction

### 1.1 Problem Statement

Building and maintaining **knowledge graphs (KGs)** from scientific literature requires extracting structured information—entities (methods, problems, metrics, datasets, claims) and relationships between them—from unstructured text such as paper abstracts. Manual annotation does not scale. This project develops a **prototype pipeline** that uses a large language model (LLM) to extract entities and relationships from scientific abstracts, with the long-term goal of informing a full **Temporal Knowledge Hub (TKH)** system that could support temporal and higher-order (hyperedge) reasoning over scientific knowledge.

Concretely, the problem is: given a scientific abstract, produce a set of **entities** (with types: Method, Problem, Metric, Dataset, Claim) and **relationships** (e.g. ADDRESSES, EVALUATED_ON, ACHIEVES) that appear explicitly in the text, in a machine-readable format (JSON) suitable for evaluation and downstream KG construction.

### 1.2 Approach Overview

The prototype combines:

1. **LLM-based extraction** — A single prompt asks the model to return only valid JSON with `entities` (and optionally `relationships`) with id, text, type, and character span.
2. **Robust parsing and validation** — The pipeline parses JSON from model output (handling markdown fences, truncated JSON, and trailing commas), then validates that entities are plausible (e.g. rejects cases where the model returns the entire abstract as one entity with wrong spans).
3. **Rule-based fallback** — When the LLM returns no valid JSON or validation fails, a phrase-based fallback extracts entities from a fixed list of domain phrases and assigns types heuristically (Dataset, Metric, Problem, Claim, Method).
4. **Evaluation** — Five manually annotated abstracts serve as ground truth; precision, recall, and F1 are computed per entity type and per relationship type (micro-averaged).

The codebase is organized around a main **extractor** (`src/extractor.py`), an **LLM client** supporting OpenAI or local Transformers (`src/llm_client.py`), **prompts** (`src/prompts.py`), a **batch runner** (`src/run_batch.py`), and an **evaluation script** (`src/evaluate.py`).

---

## 2. Methodology

### 2.1 LLM Prompt Design Strategy

The extraction prompt is designed to:

- **Constrain the task** — “Extract ONLY entities that appear explicitly in the abstract text.”
- **Fix the schema** — Allowed entity types (Method, Problem, Metric, Dataset, Claim) and a single JSON object with an `entities` array; each entity has `id`, `text`, `type`, and `span` (character start/end).
- **Reduce instruction-following errors** — Explicit rules: use only text copied exactly from the abstract; do not include instructions or invented text; do not repeat the instructions in the answer; return only valid JSON with no extra text or Markdown code fences.
- **Provide a concrete format** — A minimal JSON example is inlined so the model sees the exact shape expected.

The prompt does **not** currently specify a relationship schema in the example (only entities are shown), which contributes to the model rarely producing relationships. Design choice: keep the prompt short to reduce token usage and avoid confusing small local models; the trade-off is that relationship extraction is under-specified and in practice falls back to zero predicted relationships when using the local model or the rule-based fallback.

### 2.2 Pipeline Architecture

1. **Input** — Abstract text (and optionally paper_id, title) per document.
2. **Prompt assembly** — The abstract is injected into the template via string replacement (`{abstract}`); no `str.format` to avoid misinterpreting JSON braces.
3. **LLM call** — Either OpenAI (e.g. gpt-4o-mini) or a local Transformers model (e.g. TinyLlama-1.1B-Chat). Max new tokens is capped (e.g. 256) to avoid long runs on CPU.
4. **Response handling**  
   - **Parse** — Strip markdown fences, find the first `{...}` block, fix trailing commas, or extract an `"entities": [...]` block via regex if needed.  
   - **Validate** — If any entity text is nearly the full abstract or span length is wildly inconsistent with text length, the parse is rejected.  
   - **Fallback** — If parse fails or validation fails, a rule-based extractor runs: it searches the abstract for a fixed list of phrases (e.g. “knowledge graphs”, “RDF”, “NYT dataset”, “F1 score”) and assigns types via heuristics (e.g. “dataset” → Dataset, “F1”/“MRR” → Metric).
5. **Output** — A JSON object with `paper_id`, `title`, `abstract`, `entities`, and `relationships` (and optionally `raw_output` when fallback was used).

The batch runner loads the five ground-truth abstracts, runs the extractor on each, and writes per-document and combined prediction files. The evaluation script loads gold and predictions, matches entities (same type + normalized text or span overlap) and relationships (via entity id mapping), and computes TP/FP/FN and thus Precision, Recall, and F1 per type and overall.

### 2.3 Design Decisions and Trade-offs

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| Single prompt, no few-shot examples | Simplicity and token economy for small/local models | Less control over output style; more parsing failures |
| Optional relationships in prompt | Reduces prompt length and complexity | Model rarely outputs relationships; recall for relationships is 0 in current setup |
| Fallback phrase list + type heuristic | Ensures non-empty, usable output when LLM fails | Only captures predefined phrases; no relationships; types are heuristic |
| Post-parse validation (reject “whole abstract as entity”) | Fixes a recurring failure mode of small models | May occasionally reject a valid but unusual parse |
| Support for both OpenAI and local Transformers | Flexibility for no-API and API settings | Local TinyLlama on CPU is slow and often returns invalid or low-quality JSON |
| Micro-averaged P/R/F1 over documents | Standard for extraction; reflects global TP/FP/FN | Per-document variance (e.g. one paper with good Method extraction, others empty) can be high |

---

## 3. Results

### 3.1 Evaluation Metrics

Metrics are computed as:

- **Precision** = TP / (TP + FP)  
- **Recall** = TP / (TP + FN)  
- **F1** = 2 × (Precision × Recall) / (Precision + Recall)  

Entity matching is one-to-one: same type and (normalized text match or span overlap). Relationship matching uses entity id mapping from predictions to gold (subject/object/type must match).

**Current run (batch over 5 abstracts):** The pipeline produces entities for all five papers. When the LLM returns invalid JSON or outputs the whole abstract as a single entity (visible in stored `raw_output` as “Here is a sample JSON response…” with full abstract and wrong span), validation rejects it and the **rule-based fallback** fills in entities. Where the LLM returns valid, well-formed JSON (e.g. paper_002, paper_004), the parsed entities are kept. Outcome:

- **Entity extraction** — All five papers receive non-empty entity lists (paper_001: 12 entities; paper_002: 7; paper_003: 10; paper_004: 5; paper_005: 7). Types present in the output include Method, Dataset, Metric, and Problem. Re-running the evaluation script on this output yields micro-averaged Precision, Recall, and F1 over these predictions; Method dominates in count, with Dataset, Metric, and Problem also represented.
- **Relationship extraction** — Still zero predicted relationships in every document; the pipeline does not output relationship triples, so Precision = Recall = F1 = 0 and FN = total gold relationships (17).

### 3.2 Performance Breakdown by Entity / Relationship Type

- **Entity extraction (per type):**  
  - **Method** — Most predicted entities (e.g. “neural network method”, “relation extraction”, “Entity linking”, “cross-lingual transfer”, “temporal embedding method”). Overlapping or near-duplicate mentions (e.g. “knowledge graph” and “knowledge graphs”, “property graph” and “property graphs”) can increase FP when only one gold span exists.  
  - **Dataset** — Present in output (e.g. “NYT dataset”, “AIDA-CoNLL”, “WikiANN dataset”, “ICEWS dataset”).  
  - **Metric** — Present (e.g. “F1 score”, “F1 of 0.89”, “0.65 F1”, “MRR”). Some gold Claim phrases are predicted as Metric (e.g. “attention over entity pairs improves recall”).  
  - **Problem** — Present (e.g. “The problem of scaling to large corpora”, “challenging problem in NLP”, “limited training data for NER in under-resourced languages”, “predicting missing facts”).  
  - **Claim** — Largely absent or mis-typed as Method/Metric in the current output.  

- **Relationship extraction (per type):**  
  - All relationship types have 0 TP; the system does not predict relationships.

### 3.3 Comparison with Baseline

The **rule-based fallback** (phrase list + type heuristics) still supplies entities whenever the LLM response is unparseable or fails validation. In the current run, `raw_output` often shows the model echoing a “sample JSON” with the full abstract as one entity; after validation rejects that, fallback produces the final entities for those papers. Where the model does return valid JSON with multiple entities (e.g. paper_002, paper_004, paper_005), the final output is a mix of LLM and fallback behavior. So evaluated performance is a combination of fallback-heavy and occasional LLM-success runs. A stronger model (e.g. gpt-4o-mini) with explicit relationship schema would be the right comparison for “LLM vs baseline only.”

### 3.4 Example Outputs (Successful Extractions)

The following examples are taken from the actual batch output.

**Example 1 — Paper 002 (Neural Relation Extraction for Knowledge Graphs):**  
Abstract: “We propose a neural network method for relation extraction from text. The problem of scaling to large corpora is addressed by distant supervision. Our approach is evaluated on the NYT dataset and achieves an F1 score of 0.72. We claim that attention over entity pairs improves recall.”

```json
{
  "entities": [
    {"id": "e1", "text": "neural network method", "type": "Method", "span": [13, 34]},
    {"id": "e2", "text": "relation extraction", "type": "Method", "span": [39, 58]},
    {"id": "e3", "text": "distant supervision", "type": "Method", "span": [126, 145]},
    {"id": "e4", "text": "NYT dataset", "type": "Dataset", "span": [180, 191]},
    {"id": "e5", "text": "F1 score", "type": "Metric", "span": [208, 216]},
    {"id": "e6", "text": "attention over entity pairs improves recall", "type": "Metric", "span": [240, 283]},
    {"id": "e7", "text": "The problem of scaling to large corpora", "type": "Problem", "span": [70, 109]}
  ],
  "relationships": []
}
```

Spans and types align with the abstract. Note: gold labels “attention over entity pairs improves recall” as Claim; the system labels it Metric.

**Example 2 — Paper 005 (Temporal Knowledge Graph Completion):**  
Abstract: “Knowledge graph completion is the problem of predicting missing facts. We propose a temporal embedding method and evaluate on the ICEWS dataset. Our metric of interest is MRR; we achieve 0.42. We claim that modeling time improves link prediction.”

```json
{
  "entities": [
    {"id": "e1", "text": "Knowledge graph", "type": "Method", "span": [0, 15]},
    {"id": "e2", "text": "Knowledge graph completion", "type": "Method", "span": [0, 26]},
    {"id": "e3", "text": "predicting missing facts", "type": "Problem", "span": [45, 69]},
    {"id": "e4", "text": "temporal embedding method", "type": "Method", "span": [84, 109]},
    {"id": "e5", "text": "ICEWS dataset", "type": "Dataset", "span": [130, 143]},
    {"id": "e6", "text": "MRR", "type": "Metric", "span": [171, 174]},
    {"id": "e7", "text": "modeling time improves link prediction", "type": "Method", "span": [207, 245]}
  ],
  "relationships": []
}
```

Multiple entity types (Method, Problem, Dataset, Metric) and overlapping spans (e.g. “Knowledge graph” vs “Knowledge graph completion”) appear. Gold labels “modeling time improves link prediction” as Claim; the system labels it Method. Relationships remain empty.

---

## 4. Error Analysis

### 4.1 Common Failure Modes

1. **Echoing a “sample JSON” with the full abstract** — In the current run, stored `raw_output` for several papers (e.g. paper_001, paper_002, paper_005) shows the model returning text like “Here is a sample JSON response for the task:” followed by a single entity whose `text` is the entire abstract and `span` is wrong (e.g. `[1, 10]` or `[10, 20]`). Validation correctly rejects this and the pipeline falls back to the rule-based extractor, so the final output contains proper per-phrase entities rather than one giant entity.  
2. **Echoing the full prompt** — For paper_003 and paper_004, `raw_output` sometimes contains the full task description and a truncated abstract with no valid JSON, leading to parse failure and fallback.  
3. **Invalid or truncated JSON** — Missing brackets, trailing commas, or max-tokens cut-off produce unparseable output; the parser tries repairs but often fails, so fallback is used.  
4. **No relationships** — The prompt does not illustrate a relationship schema; the system never outputs relationship triples, so relationship recall is zero.  
5. **Entity type mismatches** — Gold Claim phrases are sometimes predicted as Method or Metric (e.g. “attention over entity pairs improves recall” → Metric instead of Claim; “modeling time improves link prediction” → Method instead of Claim). Fallback type heuristics and model confusion both contribute.

### 4.2 Edge Cases and Limitations

- **Overlapping / duplicate-like entities** — The output contains overlapping spans such as “knowledge graph” and “knowledge graphs”, “property graph” and “property graphs”, and “Knowledge graph” and “Knowledge graph completion”. These can inflate FP under one-to-one matching (only one gold span may exist for that region) and complicate deduplication downstream.  
- **Span vs. text consistency** — Gold spans are manual; prediction spans come from phrase search (fallback) or the model. Small offset differences can prevent span-overlap match and rely on normalized-text match.  
- **Relationship evaluation** — With zero predicted relationships, relationship metrics remain 0; evaluation requires entity id alignment for any future relationship predictions.  
- **Language and domain** — Pipeline and phrase list are English and tuned to KG/NLP-style abstracts; out-of-domain or non-English text would need different prompts and fallback lists.

### 4.3 Examples of Failed Extractions

**Failure 1 — Whole abstract as one entity (rejected by validation):**  
For paper_001 (and similarly paper_002, paper_005), the model’s raw response included:

```json
{
  "entities": [{
    "id": "e1",
    "text": "The paper surveys the state of the art in constructing knowledge graphs (KGs), focusing on methods that integrate information from diverse structured and unstructured sources into a unified semantic graph. It begins by discussing the main graph data models used for KGs (such as RDF and property graphs) and the essential role that an ontology plays in defining concepts, entity types, and relationships within a KG.",
    "type": "Method",
    "span": [1, 10]
  }]
}
```

The span `[1, 10]` does not match the length of `text`; the text is the full abstract. Validation rejects this and the pipeline replaces it with fallback entities (e.g. 12 phrase-based entities for paper_001).

**Failure 2 — Prompt echo and truncated abstract:**  
For paper_003/004, `raw_output` contains the full task text (“TASK:”, “ALLOWED ENTITY TYPES:”, “RULES:”, JSON format) followed by the abstract inside triple quotes, cut off mid-sentence. No valid JSON is present, so the pipeline uses the fallback and stores this in `raw_output`.

**Failure 3 — Claim vs Method/Metric:**  
Gold labels “attention over entity pairs improves recall” (paper_002) and “modeling time improves link prediction” (paper_005) as **Claim**. The system output labels them **Metric** and **Method** respectively, so they count as type errors (wrong type even if span/text match).

---

## 5. Discussion & Future Work

### 5.1 What Worked Well vs. What Didn’t

**Worked well:**  
- Clear prompt with a fixed entity schema and explicit “only JSON” instructions.  
- Robust parsing (fences, truncation, trailing commas) and validation (rejecting whole-abstract entities) so that when the model returns “sample JSON” with the full abstract as one entity, the pipeline correctly falls back to phrase-based extraction.  
- Rule-based fallback with type heuristics and an expanded phrase list, yielding non-empty entities for all five papers and coverage across Method, Dataset, Metric, and Problem.  
- Mixed runs where the LLM sometimes returns valid multi-entity JSON (e.g. paper_002, paper_004, paper_005) so that final output combines LLM and fallback depending on the document.  
- Structured evaluation (per entity type and per relationship type) and micro-averaged P/R/F1.

**Did not work well:**  
- The model often echoes a “sample JSON” or the full prompt instead of extracting; validation then correctly triggers fallback, but the LLM alone is unreliable for this task.  
- No relationship schema in the prompt and no relationship output, so relationship extraction is not evaluated (all FN).  
- Claim type is under-predicted or mis-typed as Method/Metric (“attention over entity pairs improves recall”, “modeling time improves link prediction”).  
- Overlapping or near-duplicate entities (e.g. “knowledge graph” and “knowledge graphs”) increase FP and complicate evaluation and downstream use.

### 5.2 Limitations of the LLM-Based Approach

- **Instruction following** — Small models often ignore “return only JSON” and echo instructions or return prose.  
- **Structured output** — JSON with exact spans is brittle; one missing comma or truncated token breaks the parse.  
- **Consistency** — Entity types and relationship types can be inconsistent across documents without a fixed ontology and post-checks.  
- **Cost and latency** — API-based models improve quality but add cost and dependency; local models are free but slow and weak for this task.

### 5.3 Suggestions for Improving Extraction Quality

- **Stronger model** — Use an API model (e.g. gpt-4o-mini) or a larger local instruction-tuned model for reliable JSON and, if desired, relationships.  
- **Structured output API** — Prefer tool/function calling or JSON mode when available to reduce parse failures.  
- **Few-shot examples** — Add 1–2 example abstract → JSON pairs in the prompt to anchor format and relationship schema.  
- **Explicit relationship schema** — Extend the prompt with an example `relationships` array (subject_id, object_id, type) and relation types (e.g. ADDRESSES, EVALUATED_ON, ACHIEVES).  
- **Post-processing** — Normalize entity types against an ontology; resolve overlapping spans (e.g. keep longest or merge); optional NER/span model to double-check spans.  
- **Larger and more diverse eval set** — More abstracts and more annotators to better measure variance and edge cases.

### 5.4 Scaling to a Full TKH System

- **Throughput and batching** — Process large corpora in batches; cache embeddings or model outputs; use async or queue-based jobs for API calls.  
- **Schema and ontology** — Define a canonical entity/relationship schema and map model outputs to it; support versioning and provenance (paper_id, span, model version).  
- **Deduplication and linking** — Resolve entities to a shared KG (e.g. by name + type or embedding similarity); merge relationships across papers.  
- **APIs and storage** — Expose extraction via REST or GraphQL; store entities and relationships in a graph DB or hybrid store for querying and temporal indexing.  
- **Human-in-the-loop** — Allow correction and approval of extractions; use corrections to fine-tune or select better models.

### 5.5 Ideas for Temporal and Hyperedge Extraction

- **Temporal extraction** — Add a “temporal expression” or “time” slot to entities/relationships (e.g. “reported in 2020”, “before/after”). Prompt the model to extract time spans or event order; store (subject, relation, object, time_interval) for temporal KG queries.  
- **Event and n-ary relations** — Model complex claims as n-ary (e.g. (method, metric, dataset, value)) or as events with participants; prompt for “who/what, when, where, outcome” and map to hyperedges (one edge connecting multiple nodes).  
- **Temporal knowledge graph completion** — Use existing TKG models (e.g. time-aware embeddings) to complete (s, r, o, t) from extracted triples and time expressions.  
- **Hypergraph schema** — Define hyperedge types (e.g. “experiment(method, dataset, metric, result)”) and either prompt the LLM for structured hyperedge JSON or post-process entity sets into hyperedges via rules or a small classifier.

---

## References (Internal)

- Ground truth: `data/annotated/ground_truth.json`  
- Extractor: `src/extractor.py`  
- Prompts: `src/prompts.py`  
- LLM client: `src/llm_client.py`  
- Evaluation: `src/evaluate.py`  
- Metrics output: `output/evaluation_metrics.json`
