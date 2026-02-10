"""
Evaluate extractor predictions against ground truth.
Computes Precision, Recall, F1 per entity type and per relationship type.
"""
import json
from pathlib import Path
from collections import defaultdict


def _norm_text(text):
    if not text or not isinstance(text, str):
        return ""
    return text.strip().lower()


def _entity_key(e):
    """Canonical key for entity matching: (type, normalized text)."""
    return (e.get("type") or "", _norm_text(e.get("text") or ""))


def _spans_overlap(a_span, b_span):
    if not a_span or not b_span or len(a_span) < 2 or len(b_span) < 2:
        return False
    a0, a1 = int(a_span[0]), int(a_span[1])
    b0, b1 = int(b_span[0]), int(b_span[1])
    return not (a1 <= b0 or b1 <= a0)


def _entities_match(gold_ent, pred_ent):
    """True if gold and predicted entity refer to the same mention."""
    g_type = (gold_ent.get("type") or "").strip()
    p_type = (pred_ent.get("type") or "").strip()
    if g_type != p_type:
        return False
    g_text = _norm_text(gold_ent.get("text"))
    p_text = _norm_text(pred_ent.get("text"))
    if g_text == p_text:
        return True
    if g_text and p_text and (g_text in p_text or p_text in g_text):
        return True
    if _spans_overlap(gold_ent.get("span"), pred_ent.get("span")):
        return True
    return False


def _match_entities(gold_entities, pred_entities):
    """
    Greedy one-to-one matching. Returns (tp, matched_gold_indices, matched_pred_indices).
    """
    matched_g = set()
    matched_p = set()
    for gi, g in enumerate(gold_entities):
        for pi, p in enumerate(pred_entities):
            if pi in matched_p:
                continue
            if _entities_match(g, p):
                matched_g.add(gi)
                matched_p.add(pi)
                break
    tp = len(matched_g)
    return tp, matched_g, matched_p


def _build_entity_id_map(gold_entities, pred_entities):
    """
    Map pred entity index -> gold entity id when they match.
    Returns dict: pred_index -> gold_id (so we can map pred subject_id/object_id to gold ids).
    """
    pred_id_to_idx = {}
    for i, p in enumerate(pred_entities):
        pid = p.get("id") or f"p{i}"
        pred_id_to_idx[pid] = i
    gold_id_by_idx = {i: (g.get("id") or f"g{i}") for i, g in enumerate(gold_entities)}
    idx_to_gold_id = {}
    for gi, g in enumerate(gold_entities):
        for pi, p in enumerate(pred_entities):
            if _entities_match(g, p):
                idx_to_gold_id[pi] = gold_id_by_idx[gi]
                break
    # pred_id -> gold_id
    pred_id_to_gold_id = {}
    for pid, pi in pred_id_to_idx.items():
        if pi in idx_to_gold_id:
            pred_id_to_gold_id[pid] = idx_to_gold_id[pi]
    return pred_id_to_gold_id


def _rel_key(rel, id_map):
    """Convert relationship to comparable key using id_map (pred id -> gold id)."""
    s = id_map.get(rel.get("subject_id") or rel.get("subject"))
    o = id_map.get(rel.get("object_id") or rel.get("object"))
    t = (rel.get("type") or "").strip()
    return (s, o, t) if s and o else None


def _match_relationships(gold_rels, pred_rels, pred_id_to_gold_id):
    """Count TP for relationships (one-to-one: each gold rel matched at most once)."""
    gold_keys = set()
    for r in gold_rels:
        s = r.get("subject_id") or r.get("subject")
        o = r.get("object_id") or r.get("object")
        t = (r.get("type") or "").strip()
        if s and o:
            gold_keys.add((s, o, t))
    tp = 0
    for p in pred_rels:
        key = _rel_key(p, pred_id_to_gold_id)
        if key and key in gold_keys:
            gold_keys.discard(key)
            tp += 1
    return tp


def _precision_recall_f1(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def evaluate_one(gold, pred):
    """
    gold / pred: dicts with keys entities, relationships (lists).
    Returns dict with entity_metrics (per type), relationship_metrics (per type), and overall.
    """
    gold_ent = gold.get("entities") or []
    pred_ent = pred.get("entities") or []
    gold_rel = gold.get("relationships") or []
    pred_rel = pred.get("relationships") or []

    # Entity matching
    tp_ent, matched_g, matched_p = _match_entities(gold_ent, pred_ent)
    fp_ent = len(pred_ent) - len(matched_p)
    fn_ent = len(gold_ent) - len(matched_g)

    # Per entity type
    entity_types = set((e.get("type") or "").strip() for e in gold_ent + pred_ent if (e.get("type") or "").strip())
    entity_metrics = {}
    for et in sorted(entity_types):
        g_list = [e for e in gold_ent if (e.get("type") or "").strip() == et]
        p_list = [e for e in pred_ent if (e.get("type") or "").strip() == et]
        tp, mg, mp = _match_entities(g_list, p_list)
        fp = len(p_list) - len(mp)
        fn = len(g_list) - len(mg)
        p, r, f1 = _precision_recall_f1(tp, fp, fn)
        entity_metrics[et] = {"TP": tp, "FP": fp, "FN": fn, "Precision": round(p, 4), "Recall": round(r, 4), "F1": round(f1, 4)}

    # Relationship matching (need pred entity id -> gold entity id)
    pred_id_to_gold_id = _build_entity_id_map(gold_ent, pred_ent)
    tp_rel = _match_relationships(gold_rel, pred_rel, pred_id_to_gold_id)
    fp_rel = max(0, len(pred_rel) - tp_rel)
    fn_rel = len(gold_rel) - tp_rel

    rel_types = set((r.get("type") or "").strip() for r in gold_rel + pred_rel if (r.get("type") or "").strip())
    relationship_metrics = {}
    for rt in sorted(rel_types):
        g_list = [r for r in gold_rel if (r.get("type") or "").strip() == rt]
        p_list = [r for r in pred_rel if (r.get("type") or "").strip() == rt]
        gold_keys_rt = set()
        for r in g_list:
            s, o = r.get("subject_id") or r.get("subject"), r.get("object_id") or r.get("object")
            if s and o:
                gold_keys_rt.add((s, o, rt))
        tp_rt = 0
        for p in p_list:
            key = _rel_key(p, pred_id_to_gold_id)
            if key and key in gold_keys_rt:
                gold_keys_rt.discard(key)
                tp_rt += 1
        fp_rt = len(p_list) - tp_rt
        fn_rt = len(g_list) - tp_rt
        p, r, f1 = _precision_recall_f1(tp_rt, fp_rt, fn_rt)
        relationship_metrics[rt] = {"TP": tp_rt, "FP": fp_rt, "FN": fn_rt, "Precision": round(p, 4), "Recall": round(r, 4), "F1": round(f1, 4)}

    overall_entity = _precision_recall_f1(tp_ent, fp_ent, fn_ent)
    overall_rel = _precision_recall_f1(tp_rel, fp_rel, fn_rel)

    return {
        "entity": {
            "overall": {"TP": tp_ent, "FP": fp_ent, "FN": fn_ent, "Precision": round(overall_entity[0], 4), "Recall": round(overall_entity[1], 4), "F1": round(overall_entity[2], 4)},
            "per_type": entity_metrics,
        },
        "relationship": {
            "overall": {"TP": tp_rel, "FP": fp_rel, "FN": fn_rel, "Precision": round(overall_rel[0], 4), "Recall": round(overall_rel[1], 4), "F1": round(overall_rel[2], 4)},
            "per_type": relationship_metrics,
        },
    }


def aggregate_metrics(per_paper_metrics):
    """Aggregate per-document metrics into macro (average per type) and micro (total TP/FP/FN)."""
    entity_tp_by_type = defaultdict(int)
    entity_fp_by_type = defaultdict(int)
    entity_fn_by_type = defaultdict(int)
    rel_tp_by_type = defaultdict(int)
    rel_fp_by_type = defaultdict(int)
    rel_fn_by_type = defaultdict(int)

    for m in per_paper_metrics:
        for et, vals in m["entity"]["per_type"].items():
            entity_tp_by_type[et] += vals["TP"]
            entity_fp_by_type[et] += vals["FP"]
            entity_fn_by_type[et] += vals["FN"]
        for rt, vals in m["relationship"]["per_type"].items():
            rel_tp_by_type[rt] += vals["TP"]
            rel_fp_by_type[rt] += vals["FP"]
            rel_fn_by_type[rt] += vals["FN"]

    entity_per_type = {}
    for et in sorted(set(entity_tp_by_type) | set(entity_fp_by_type) | set(entity_fn_by_type)):
        tp = entity_tp_by_type[et]
        fp = entity_fp_by_type[et]
        fn = entity_fn_by_type[et]
        p, r, f1 = _precision_recall_f1(tp, fp, fn)
        entity_per_type[et] = {"TP": tp, "FP": fp, "FN": fn, "Precision": round(p, 4), "Recall": round(r, 4), "F1": round(f1, 4)}

    rel_per_type = {}
    for rt in sorted(set(rel_tp_by_type) | set(rel_fp_by_type) | set(rel_fn_by_type)):
        tp = rel_tp_by_type[rt]
        fp = rel_fp_by_type[rt]
        fn = rel_fn_by_type[rt]
        p, r, f1 = _precision_recall_f1(tp, fp, fn)
        rel_per_type[rt] = {"TP": tp, "FP": fp, "FN": fn, "Precision": round(p, 4), "Recall": round(r, 4), "F1": round(f1, 4)}

    micro_ent_tp = sum(entity_tp_by_type.values())
    micro_ent_fp = sum(entity_fp_by_type.values())
    micro_ent_fn = sum(entity_fn_by_type.values())
    micro_rel_tp = sum(rel_tp_by_type.values())
    micro_rel_fp = sum(rel_fp_by_type.values())
    micro_rel_fn = sum(rel_fn_by_type.values())

    return {
        "entity": {
            "micro_overall": {**dict(zip(["TP", "FP", "FN"], [micro_ent_tp, micro_ent_fp, micro_ent_fn])), "Precision": round(_precision_recall_f1(micro_ent_tp, micro_ent_fp, micro_ent_fn)[0], 4), "Recall": round(_precision_recall_f1(micro_ent_tp, micro_ent_fp, micro_ent_fn)[1], 4), "F1": round(_precision_recall_f1(micro_ent_tp, micro_ent_fp, micro_ent_fn)[2], 4)},
            "per_type": entity_per_type,
        },
        "relationship": {
            "micro_overall": {**dict(zip(["TP", "FP", "FN"], [micro_rel_tp, micro_rel_fp, micro_rel_fn])), "Precision": round(_precision_recall_f1(micro_rel_tp, micro_rel_fp, micro_rel_fn)[0], 4), "Recall": round(_precision_recall_f1(micro_rel_tp, micro_rel_fp, micro_rel_fn)[1], 4), "F1": round(_precision_recall_f1(micro_rel_tp, micro_rel_fp, micro_rel_fn)[2], 4)},
            "per_type": rel_per_type,
        },
    }


def main():
    project_root = Path(__file__).resolve().parent.parent
    gold_path = project_root / "data" / "annotated" / "ground_truth.json"
    pred_path = project_root / "output" / "predictions" / "all_predictions.json"

    with open(gold_path, "r", encoding="utf-8") as f:
        gold_list = json.load(f)
    with open(pred_path, "r", encoding="utf-8") as f:
        pred_list = json.load(f)

    gold_by_id = {g["paper_id"]: g for g in gold_list}
    pred_by_id = {p["paper_id"]: p for p in pred_list}

    per_paper = []
    for g in gold_list:
        pid = g["paper_id"]
        pred = pred_by_id.get(pid)
        if not pred:
            print(f"Warning: no prediction for {pid}, skipping.")
            continue
        metrics = evaluate_one(g, pred)
        per_paper.append(metrics)

    aggregated = aggregate_metrics(per_paper)

    # Print report
    print("\n" + "=" * 60)
    print("EVALUATION REPORT (Micro-averaged over 5 papers)")
    print("=" * 60)
    print("\n--- Entity extraction (overall) ---")
    e = aggregated["entity"]["micro_overall"]
    print(f"  Precision = TP/(TP+FP) = {e['TP']}/({e['TP']}+{e['FP']}) = {e['Precision']}")
    print(f"  Recall    = TP/(TP+FN) = {e['TP']}/({e['TP']}+{e['FN']}) = {e['Recall']}")
    print(f"  F1 Score  = 2*P*R/(P+R) = {e['F1']}")
    print("\n--- Entity extraction (per entity type) ---")
    for et, vals in aggregated["entity"]["per_type"].items():
        print(f"  [{et}] P={vals['Precision']}, R={vals['Recall']}, F1={vals['F1']}  (TP={vals['TP']}, FP={vals['FP']}, FN={vals['FN']})")
    print("\n--- Relationship extraction (overall) ---")
    r = aggregated["relationship"]["micro_overall"]
    print(f"  Precision = {r['Precision']}, Recall = {r['Recall']}, F1 = {r['F1']}  (TP={r['TP']}, FP={r['FP']}, FN={r['FN']})")
    print("\n--- Relationship extraction (per relationship type) ---")
    for rt, vals in aggregated["relationship"]["per_type"].items():
        print(f"  [{rt}] P={vals['Precision']}, R={vals['Recall']}, F1={vals['F1']}  (TP={vals['TP']}, FP={vals['FP']}, FN={vals['FN']})")
    print("=" * 60)

    # Save metrics JSON
    out_path = project_root / "output" / "evaluation_metrics.json"
    report = {"per_paper": per_paper, "aggregated": aggregated}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nMetrics saved to {out_path}")


if __name__ == "__main__":
    main()
