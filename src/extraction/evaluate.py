"""Quantitative evaluation of NER, SBERT Entity Resolution (with threshold sweep), and RE."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

from .config import ABOX_CSV_PATH, DATA_STRUCTURED_DIR, ER_THRESHOLD, EVAL_METRICS_PATH, EVAL_PATH, TBOX_PATH
from .entity_resolver import SbertEntityResolver
from .ner_pipeline import build_ner_nlp, extract_document
from .relation_extractor import SbertRelationExtractor


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def main() -> None:
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        gold_data: List[Dict[str, Any]] = json.load(f)

    nlp = build_ner_nlp(DATA_STRUCTURED_DIR)
    resolver = SbertEntityResolver(tbox_path=TBOX_PATH, abox_path=ABOX_CSV_PATH)
    rel_extractor = SbertRelationExtractor(resolver=resolver, model=resolver.model)

    # 1. NER evaluation + capture parsed docs for ER/RE
    ner_tp = ner_fp = ner_fn = 0
    per_label_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    parsed_docs = []

    for item in gold_data:
        out = extract_document(nlp, item["text"])
        parsed_docs.append((item, out))

        gold_set: Set[Tuple[str, str]] = {(e["text"].lower(), e["label"]) for e in item["entities"]}
        pred_set: Set[Tuple[str, str]] = {(e["text"].lower(), e["label"]) for e in out["entities"]}

        tp_set = gold_set & pred_set
        fp_set = pred_set - gold_set
        fn_set = gold_set - pred_set

        ner_tp += len(tp_set)
        ner_fp += len(fp_set)
        ner_fn += len(fn_set)

        for _, lbl in tp_set:
            per_label_counts[lbl]["tp"] += 1
        for _, lbl in fp_set:
            per_label_counts[lbl]["fp"] += 1
        for _, lbl in fn_set:
            per_label_counts[lbl]["fn"] += 1

    ner_overall = _prf(ner_tp, ner_fp, ner_fn)
    ner_by_label = {lbl: _prf(c["tp"], c["fp"], c["fn"]) for lbl, c in sorted(per_label_counts.items())}

    # 2. SBERT Entity Resolution threshold sweep
    thresholds = [0.60, 0.65, 0.70, 0.72, 0.75, 0.80, 0.85]
    er_sweep: List[Dict[str, Any]] = []

    for th in thresholds:
        correct_in_ont = 0
        total_in_ont = 0
        correct_out_ont = 0
        total_out_ont = 0
        tp_er = fp_er = fn_er = 0

        for item in gold_data:
            for ge in item["entities"]:
                res = resolver.resolve(ge["text"], entity_label=ge["label"], threshold=th)
                pred_uri = res["prefixed_uri"]
                gold_uri = ge["uri"]

                if gold_uri is None:
                    total_out_ont += 1
                    if pred_uri is None:
                        correct_out_ont += 1
                    else:
                        fp_er += 1
                else:
                    total_in_ont += 1
                    if pred_uri == gold_uri:
                        correct_in_ont += 1
                        tp_er += 1
                    elif pred_uri is None:
                        fn_er += 1
                    else:
                        fp_er += 1
                        fn_er += 1

        prf = _prf(tp_er, fp_er, fn_er)
        overall_acc = (correct_in_ont + correct_out_ont) / (total_in_ont + total_out_ont)
        er_sweep.append(
            {
                "threshold": th,
                "in_ontology_correct": f"{correct_in_ont}/{total_in_ont}",
                "out_of_ontology_rejected": f"{correct_out_ont}/{total_out_ont}",
                "accuracy": round(overall_acc, 4),
                **prf,
            }
        )

    # 3. End-to-end Relation Extraction evaluation at configured ER_THRESHOLD
    re_tp = re_fp = re_fn = 0
    re_details: List[Dict[str, Any]] = []

    for item, out in parsed_docs:
        resolved_ents = []
        for ent in out["entities"]:
            res = resolver.resolve(ent["text"], entity_label=ent["label"], threshold=ER_THRESHOLD)
            resolved_ents.append({**ent, **res})

        pred_triples = rel_extractor.extract_relations(out["_doc"], resolved_ents)
        gold_set = {(r["subject"], r["predicate"], r["object"]) for r in item["relations"]}
        pred_set = {(r["subject_uri"], r["predicate_uri"], r["object_uri"]) for r in pred_triples}

        tp_s = gold_set & pred_set
        fp_s = pred_set - gold_set
        fn_s = gold_set - pred_set
        re_tp += len(tp_s)
        re_fp += len(fp_s)
        re_fn += len(fn_s)

        if fp_s or fn_s:
            re_details.append(
                {
                    "id": item["id"],
                    "text": item["text"],
                    "false_positives": [list(x) for x in sorted(fp_s)],
                    "false_negatives": [list(x) for x in sorted(fn_s)],
                }
            )

    re_overall = _prf(re_tp, re_fp, re_fn)

    metrics = {
        "eval_sentences": len(gold_data),
        "configured_er_threshold": ER_THRESHOLD,
        "ner_overall": ner_overall,
        "ner_by_label": ner_by_label,
        "er_threshold_sweep": er_sweep,
        "re_overall": re_overall,
        "re_error_cases": re_details,
    }

    EVAL_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("=== HASIL EVALUASI KUANTITATIF (GOLD SET 20 KALIMAT) ===")
    print(f"NER Overall  : P={ner_overall['precision']:.4f} | R={ner_overall['recall']:.4f} | F1={ner_overall['f1']:.4f}")
    for lbl, m in ner_by_label.items():
        print(f"  - {lbl:20s}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} (TP={m['tp']}, FP={m['fp']}, FN={m['fn']})")

    print("\nSBERT Entity Resolution Threshold Sweep:")
    for row in er_sweep:
        mark = " <-- aktif" if row["threshold"] == ER_THRESHOLD else ""
        print(
            f"  th={row['threshold']:.2f} | Acc={row['accuracy']:.4f} | "
            f"F1={row['f1']:.4f} | In={row['in_ontology_correct']} | "
            f"OutRejected={row['out_of_ontology_rejected']}{mark}"
        )

    print(f"\nRE Overall   : P={re_overall['precision']:.4f} | R={re_overall['recall']:.4f} | F1={re_overall['f1']:.4f}")
    if re_details:
        print(f"RE Mismatches ({len(re_details)}):")
        for d in re_details:
            print(f"  [{d['id']}] FP={d['false_positives']} FN={d['false_negatives']}")


if __name__ == "__main__":
    main()
