"""Interactive Live Demo CLI for Milestone 2 (Raw Paragraph -> NER -> SBERT -> Clean RDF Turtle)."""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

from rdflib import Graph

from .config import ABOX_CSV_PATH, DATA_STRUCTURED_DIR, ER_THRESHOLD, TBOX_PATH
from .entity_resolver import SbertEntityResolver
from .ner_pipeline import build_ner_nlp, extract_document
from .relation_extractor import SbertRelationExtractor
from .text_to_rdf import triples_to_rdf_graph

SAMPLES: Dict[int, str] = {
    1: (
        "Macan loreng sumatera menghadapi ancaman serius akibat alih fungsi hutan dan perburuan liar. "
        "Sementara itu, badak bercula satu hanya bertahan hidup di TN Ujung Kulon, berstatus Critically Endangered, "
        "dan dilindungi oleh UU No. 5 Tahun 1990."
    ),
    2: (
        "Curik bali terdaftar dalam Apendiks I CITES dan terancam oleh cagebird trade di Taman Nasional Bali Barat. "
        "Dalam catatan lain di Papua, ditemukan Cenderawasih Kuning di Taman Nasional Lorentz."
    ),
    3: (
        "Sumatran tiger and Javan rhino are threatened by illegal wildlife trade. "
        "Di perairan Papua, hiu tutul ditemukan di KKP Kaimana dan dilindungi oleh Kepmen KP No. 18/KEPMEN-KP/2013."
    ),
}


def run_demo(text: str) -> None:
    print("=" * 78)
    print("LIVE DEMO MILESTONE 2: EKSTRAKSI PENGETAHUAN OTOMATIS -> RDF TURTLE BERSIH")
    print("=" * 78)
    print(f"\n[INPUT TEKS MENTAH]\n{text}\n")

    nlp = build_ner_nlp(DATA_STRUCTURED_DIR)
    resolver = SbertEntityResolver(tbox_path=TBOX_PATH, abox_path=ABOX_CSV_PATH)
    rel_extractor = SbertRelationExtractor(resolver=resolver, model=resolver.model)
    base_abox = Graph().parse(str(ABOX_CSV_PATH), format="turtle")

    out = extract_document(nlp, text)
    doc = out["_doc"]

    print(f"[1. TOKENIZATION & DEPENDENCY PARSING] (Total token: {len(out['tokens'])})")
    for tok in out["tokens"][:12]:
        print(f"  {tok['text']:18s} POS={tok['pos']:6s} DEP={tok['dep']:10s} HEAD={tok['head']}")
    if len(out["tokens"]) > 12:
        print("  ...")

    print("\n[2. NAMED ENTITY RECOGNITION (spaCy + IndoBERT + Domain Rules)]")
    for ent in out["entities"]:
        print(f"  - '{ent['text']}' -> [{ent['label']}]")

    print(f"\n[3. SBERT ENTITY RESOLUTION (Cosine Similarity, threshold={ER_THRESHOLD})]")
    resolved_entities: List[Dict[str, Any]] = []
    for ent in out["entities"]:
        res = resolver.resolve(ent["text"], entity_label=ent["label"])
        resolved_entities.append({**ent, **res})
        if res["status"] == "RESOLVED":
            print(
                f"  [RESOLVED]     '{ent['text']}' -> {res['prefixed_uri']} "
                f"(score={res['score']:.4f}, term='{res['matched_term']}')"
            )
        else:
            top1 = res["top_candidates"][0] if res["top_candidates"] else {}
            print(
                f"  [NEEDS_REVIEW] '{ent['text']}' -> DITOLAK MASUK GRAF "
                f"(max_score={res['score']:.4f} < {ER_THRESHOLD}, nearest={top1.get('prefixed_uri')})"
            )

    print("\n[4. RELATION EXTRACTION (Dependency + SBERT Predicate Matching)]")
    triples = rel_extractor.extract_relations(doc, resolved_entities)
    if not triples:
        print("  (Tidak ada relasi valid yang memenuhi domain/range & threshold)")
    for tr in triples:
        print(
            f"  ({tr['subject_uri']}, {tr['predicate_uri']}, {tr['object_uri']}) "
            f"| frasa='{tr['relation_phrase']}' | score={tr['similarity_score']:.4f}"
        )

    rdf_graph = triples_to_rdf_graph(triples, base_abox=base_abox, source_id="S06", doc_id="DEMO")
    turtle_str = rdf_graph.serialize(format="turtle")
    Graph().parse(data=turtle_str, format="turtle")

    print(f"\n[5. OUTPUT RDF TURTLE BERSIH ({len(rdf_graph)} triples, valid syntax)]")
    print(turtle_str)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Demo Ekstraksi Pengetahuan Tahap 2")
    parser.add_argument("--sample", type=int, choices=[1, 2, 3], help="Gunakan paragraf sampel bawaan (1, 2, atau 3)")
    parser.add_argument("--text", type=str, help="Teks paragraf mentah kustom")
    args = parser.parse_args()

    if args.text:
        run_demo(args.text)
    elif args.sample:
        run_demo(SAMPLES[args.sample])
    else:
        print("Masukkan paragraf teks mentah (Enter 2x untuk proses, atau kosongkan untuk Sampel 1):")
        lines = []
        while True:
            try:
                line = input()
            except EOFError:
                break
            if not line.strip():
                break
            lines.append(line)
        user_text = " ".join(lines).strip() or SAMPLES[1]
        run_demo(user_text)


if __name__ == "__main__":
    main()
