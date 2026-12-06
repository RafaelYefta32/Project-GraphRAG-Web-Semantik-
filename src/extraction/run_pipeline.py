"""End-to-end Stage 2 pipeline: CSV -> A-Box, Raw Corpus -> NER/ER/RE -> RDF Turtle + Validation."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from rdflib import Graph

from .build_tbox_abox import build_abox, build_tbox
from .config import (
    ABOX_CSV_PATH,
    ABOX_EXTRACTED_PATH,
    ABOX_MERGED_PATH,
    CORPUS_PATH,
    DATA_STRUCTURED_DIR,
    ER_LOG_PATH,
    EXTRACTED_TRIPLES_LOG_PATH,
    LOD_CSV_PATH,
    LOD_TTL_PATH,
    NER_LOG_PATH,
    OUTPUTS_DIR,
    TBOX_PATH,
)
from .entity_resolver import SbertEntityResolver
from .ner_pipeline import build_ner_nlp, extract_document
from .relation_extractor import SbertRelationExtractor
from .text_to_rdf import create_bound_graph, triples_to_rdf_graph
from .validator import validate_stage2_abox


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Step A: Build base T-Box and CSV A-Box
    tbox = build_tbox()
    tbox.serialize(destination=str(TBOX_PATH), format="turtle")

    csv_abox = build_abox(DATA_STRUCTURED_DIR)
    csv_abox.serialize(destination=str(ABOX_CSV_PATH), format="turtle")
    print(f"[Step A] CSV A-Box generated: {ABOX_CSV_PATH} ({len(csv_abox)} triples)")

    # Step B: Load NLP + SBERT models and process unstructured corpus
    nlp = build_ner_nlp(DATA_STRUCTURED_DIR)
    resolver = SbertEntityResolver(tbox_path=TBOX_PATH, abox_path=ABOX_CSV_PATH)
    rel_extractor = SbertRelationExtractor(resolver=resolver, model=resolver.model)

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        corpus: List[Dict[str, Any]] = json.load(f)

    ner_logs: List[Dict[str, Any]] = []
    er_rows: List[Dict[str, Any]] = []
    all_triples_logs: List[Dict[str, Any]] = []

    extracted_abox = create_bound_graph()

    for doc_entry in corpus:
        doc_id = doc_entry["doc_id"]
        source_id = doc_entry.get("source_id")
        title = doc_entry.get("title", "")
        text = doc_entry["text"]

        nlp_out = extract_document(nlp, text)
        spacy_doc = nlp_out["_doc"]

        ner_logs.append(
            {
                "doc_id": doc_id,
                "source_id": source_id,
                "title": title,
                "text": text,
                "sentences": nlp_out["sentences"],
                "token_count": len(nlp_out["tokens"]),
                "sample_dependencies": nlp_out["tokens"][:15],
                "transformer_raw_entities": nlp_out["transformer_raw_entities"],
                "merged_entities": nlp_out["entities"],
            }
        )

        # Entity Resolution via SBERT
        resolved_entities: List[Dict[str, Any]] = []
        for ent in nlp_out["entities"]:
            res = resolver.resolve(ent["text"], entity_label=ent["label"])
            merged = {**ent, **res}
            resolved_entities.append(merged)

            top1 = res["top_candidates"][0] if res["top_candidates"] else {}
            er_rows.append(
                {
                    "doc_id": doc_id,
                    "mention": ent["text"],
                    "ner_label": ent["label"],
                    "status": res["status"],
                    "resolved_uri": res["prefixed_uri"] or "",
                    "cosine_score": res["score"],
                    "closest_search_term": res["matched_term"] or top1.get("matched_term", ""),
                    "closest_candidate_uri": top1.get("prefixed_uri", ""),
                }
            )

        # Relation Extraction via Dependency + SBERT
        doc_triples = rel_extractor.extract_relations(spacy_doc, resolved_entities)
        for tr in doc_triples:
            all_triples_logs.append({"doc_id": doc_id, "source_id": source_id, **tr})

        doc_rdf = triples_to_rdf_graph(
            doc_triples,
            base_abox=csv_abox,
            source_id=source_id,
            doc_id=doc_id,
        )
        for triple in doc_rdf:
            extracted_abox.add(triple)

    # Save logs and extracted A-Box
    with open(NER_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(ner_logs, f, ensure_ascii=False, indent=2)

    with open(ER_LOG_PATH, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "doc_id",
            "mention",
            "ner_label",
            "status",
            "resolved_uri",
            "cosine_score",
            "closest_search_term",
            "closest_candidate_uri",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(er_rows)

    with open(EXTRACTED_TRIPLES_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(all_triples_logs, f, ensure_ascii=False, indent=2)

    extracted_abox.serialize(destination=str(ABOX_EXTRACTED_PATH), format="turtle")

    # Step C: Merge CSV A-Box + Extracted A-Box (+ Stage 3 LOD owl:sameAs if available)
    merged_abox = create_bound_graph()
    for triple in csv_abox:
        merged_abox.add(triple)
    for triple in extracted_abox:
        merged_abox.add(triple)

    lod_triples_cnt = 0
    if LOD_CSV_PATH.exists():
        from src.lod.link_entities import build_lod_graph

        lod_graph, lod_errors, _ = build_lod_graph(LOD_CSV_PATH, reference_abox=merged_abox)
        if lod_errors:
            print(f"\n[GAGAL LOD LINKING] {len(lod_errors)} kesalahan:")
            for e in lod_errors:
                print(f"  - {e}")
            sys.exit(1)
        lod_graph.serialize(destination=str(LOD_TTL_PATH), format="turtle")
        for triple in lod_graph:
            merged_abox.add(triple)
        lod_triples_cnt = len(lod_graph)

    merged_abox.serialize(destination=str(ABOX_MERGED_PATH), format="turtle")

    # Re-parse serialized file and run Stage 2 validation
    Graph().parse(str(ABOX_MERGED_PATH), format="turtle")
    errors, stats = validate_stage2_abox(TBOX_PATH, ABOX_MERGED_PATH)

    resolved_cnt = sum(1 for r in er_rows if r["status"] == "RESOLVED")
    review_cnt = sum(1 for r in er_rows if r["status"] == "NEEDS_REVIEW")

    print("\n=== RINGKASAN PIPELINE TAHAP 2 ===")
    print(f"Dokumen korpus diproses   : {len(corpus)}")
    print(f"Entitas terdeteksi (NER)  : {len(er_rows)} (RESOLVED={resolved_cnt}, NEEDS_REVIEW={review_cnt})")
    print(f"Relasi terekstrak (RE)    : {len(all_triples_logs)}")
    print(f"Triples A-Box CSV         : {len(csv_abox)}")
    print(f"Triples A-Box Ekstraksi   : {len(extracted_abox)}")
    print(f"Triples LOD (sameAs/seeAlso): {lod_triples_cnt}")
    print(f"Triples A-Box Gabungan    : {stats['abox_triples']} ({ABOX_MERGED_PATH})")
    print(f"Individu A-Box Gabungan   : {stats['individuals']}")
    print(f"Pelanggaran Functional    : {stats['functional_violations']}")
    print(f"Kebocoran Tahap 4         : {stats['stage4_leakage']}")

    if errors:
        print(f"\n[GAGAL VALIDASI] {len(errors)} kesalahan:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    print("\n[VALIDASI SUKSES] data_abox.ttl bersih (0 kesalahan logika).")


if __name__ == "__main__":
    main()
