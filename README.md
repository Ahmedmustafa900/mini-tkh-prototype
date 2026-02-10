# Mini TKH Prototype

This repository contains a small research prototype for extracting
entities and relationships from scientific paper abstracts using LLMs.

## Features
- LLM-based entity extraction
- LLM-based relationship extraction
- JSON knowledge graph output
- Designed as a proof-of-concept for the TKH project

## Setup
```bash
pip install -r requirements.txt
python src/extractor.py \
  --input data/sample_abstracts/paper1.txt \
  --output output/paper1.json
