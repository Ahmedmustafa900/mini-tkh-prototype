import json


def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


__all__ = ["load_text", "save_json"]

