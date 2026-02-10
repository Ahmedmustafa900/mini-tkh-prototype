"""
Prompt templates for mini-tkh-prototype.

This module defines the main entity / relationship extraction prompt.
"""

ENTITY_RELATION_PROMPT = """
You are given a scientific paper abstract.

TASK:
Extract ONLY entities that appear explicitly in the abstract text.

ALLOWED ENTITY TYPES:
- Method
- Problem
- Metric
- Dataset
- Claim

RULES:
- Use ONLY text copied exactly from the abstract.
- DO NOT include instructions, schema descriptions, or invented text.
- If no entities of a type exist, return none.
 - Do NOT repeat these instructions in your answer.

Return ONLY valid JSON in this format (a single JSON object, no extra text, no Markdown code fences):

{
  "entities": [
    {
      "id": "e1",
      "text": "...",
      "type": "Method",
      "span": [start, end]
    }
  ]
}

ABSTRACT:
\"\"\"{abstract}\"\"\"
"""


