"""Build, verify, and merge Stage 3 Linked Open Data (owl:sameAs) links to Wikidata & DBpedia.

Usage:
    python -m src.lod.link_entities
    python -m src.lod.link_entities --verify
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from src.extraction.config import (
    ABOX_CSV_PATH,
    ABOX_EXTRACTED_PATH,
    ABOX_MERGED_PATH,
    DBR,
    EX,
    LOD_CSV_PATH,
    LOD_STATS_PATH,
    LOD_TTL_PATH,
    OUTPUTS_DIR,
    TBOX_PATH,
    WD,
)
from src.extraction.text_to_rdf import create_bound_graph
from src.extraction.validator import validate_stage2_abox

USER_AGENT = "KonservasiGraphRAG-LOD/1.0 (https://example.org/konservasi; academic-in264@example.org)"
WD_API = "https://www.wikidata.org/w/api.php"
DBP_SPARQL = "https://dbpedia.org/sparql"

ALLOWED_PREDICATES = {
    "owl:sameAs": OWL.sameAs,
    "rdfs:seeAlso": RDFS.seeAlso,
}


def load_lod_mappings(csv_path: Path = LOD_CSV_PATH) -> List[Dict[str, str]]:
    """Read curated entity-linking mappings from CSV."""
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        return [
            {k: (v.strip() if isinstance(v, str) else "") for k, v in row.items()}
            for row in csv.DictReader(f)
            if (row.get("local_id") or "").strip()
        ]


def build_lod_graph(
    csv_path: Path = LOD_CSV_PATH,
    reference_abox: Graph | None = None,
) -> Tuple[Graph, List[str], Dict[str, Any]]:
    """Convert lod_links.csv into an rdflib.Graph and check identity consistency."""
    rows = load_lod_mappings(csv_path)
    g = create_bound_graph()
    errors: List[str] = []

    known_individuals: set[URIRef] = set()
    if reference_abox is not None:
        known_individuals = {
            s
            for s in reference_abox.subjects(RDF.type, OWL.NamedIndividual)
            if isinstance(s, URIRef)
        }

    seen_local_ids: set[str] = set()
    sameas_targets: Dict[URIRef, List[str]] = defaultdict(list)

    by_category: Counter[str] = Counter()
    sameas_wd_cnt = 0
    sameas_dbr_cnt = 0
    seealso_wd_cnt = 0
    seealso_dbr_cnt = 0
    unmapped_cnt = 0
    linked_sameas_entities: set[str] = set()
    linked_seealso_entities: set[str] = set()

    for idx, row in enumerate(rows, start=2):
        local_id = row["local_id"]
        category = row.get("entity_category", "Unknown")
        pred_key = row.get("link_predicate", "")
        qid = row.get("wikidata_qid", "")
        dbr_name = row.get("dbpedia_resource", "")

        if local_id in seen_local_ids:
            errors.append(f"Baris {idx}: local_id duplikat '{local_id}'.")
            continue
        seen_local_ids.add(local_id)

        subj = EX[local_id]
        if known_individuals and subj not in known_individuals:
            errors.append(f"Baris {idx}: ex:{local_id} tidak ditemukan sebagai owl:NamedIndividual di A-Box.")
            continue

        if not pred_key or pred_key.upper() == "NONE":
            unmapped_cnt += 1
            continue

        pred = ALLOWED_PREDICATES.get(pred_key)
        if pred is None:
            errors.append(f"Baris {idx}: predikat tidak valid '{pred_key}' pada ex:{local_id}.")
            continue

        if not qid and not dbr_name:
            unmapped_cnt += 1
            continue

        if qid:
            if not (qid.startswith("Q") and qid[1:].isdigit()):
                errors.append(f"Baris {idx}: format Wikidata Q-ID tidak valid '{qid}' pada ex:{local_id}.")
            else:
                wd_uri = WD[qid]
                g.add((subj, pred, wd_uri))
                if pred == OWL.sameAs:
                    sameas_wd_cnt += 1
                    linked_sameas_entities.add(local_id)
                    sameas_targets[wd_uri].append(f"ex:{local_id}")
                else:
                    seealso_wd_cnt += 1
                    linked_seealso_entities.add(local_id)

        if dbr_name:
            if " " in dbr_name or dbr_name.startswith("http"):
                errors.append(
                    f"Baris {idx}: dbpedia_resource harus local name tanpa spasi/URL '{dbr_name}' pada ex:{local_id}."
                )
            else:
                dbr_uri = DBR[urllib.parse.quote(dbr_name, safe="()_,-.:'")]
                g.add((subj, pred, dbr_uri))
                if pred == OWL.sameAs:
                    sameas_dbr_cnt += 1
                    linked_sameas_entities.add(local_id)
                    sameas_targets[dbr_uri].append(f"ex:{local_id}")
                else:
                    seealso_dbr_cnt += 1
                    linked_seealso_entities.add(local_id)

        if pred == OWL.sameAs:
            by_category[category] += 1

    for ext_uri, locals_list in sorted(sameas_targets.items(), key=lambda x: str(x[0])):
        if len(locals_list) > 1:
            errors.append(
                f"Konflik owl:sameAs: {ext_uri} ditautkan ke lebih dari satu individu lokal ({locals_list})."
            )

    stats: Dict[str, Any] = {
        "total_catalog_rows": len(rows),
        "entities_linked_sameAs": len(linked_sameas_entities),
        "entities_linked_seeAlso": len(linked_seealso_entities),
        "entities_unmapped": unmapped_cnt,
        "sameAs_triples_total": sameas_wd_cnt + sameas_dbr_cnt,
        "sameAs_wikidata_triples": sameas_wd_cnt,
        "sameAs_dbpedia_triples": sameas_dbr_cnt,
        "seeAlso_triples_total": seealso_wd_cnt + seealso_dbr_cnt,
        "seeAlso_wikidata_triples": seealso_wd_cnt,
        "seeAlso_dbpedia_triples": seealso_dbr_cnt,
        "total_lod_triples": len(g),
        "sameAs_by_category": dict(sorted(by_category.items())),
    }
    return g, errors, stats


def verify_external_links(csv_path: Path = LOD_CSV_PATH) -> Dict[str, Any]:
    """Verify Wikidata Q-IDs via Wikidata Action API and DBpedia URIs via SPARQL."""
    rows = load_lod_mappings(csv_path)
    qids = sorted({r["wikidata_qid"] for r in rows if r.get("wikidata_qid")})
    dbrs = sorted({r["dbpedia_resource"] for r in rows if r.get("dbpedia_resource")})

    wd_status: Dict[str, Dict[str, Any]] = {}
    for i in range(0, len(qids), 45):
        chunk = qids[i : i + 45]
        url = WD_API + "?" + urllib.parse.urlencode(
            {
                "action": "wbgetentities",
                "ids": "|".join(chunk),
                "props": "labels|descriptions|sitelinks",
                "languages": "en|id",
                "sitefilter": "enwiki",
                "format": "json",
            }
        )
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for q in chunk:
            ent = data.get("entities", {}).get(q, {})
            missing = "missing" in ent
            wd_status[q] = {
                "exists": not missing,
                "label_en": ent.get("labels", {}).get("en", {}).get("value", ""),
                "label_id": ent.get("labels", {}).get("id", {}).get("value", ""),
                "desc_en": ent.get("descriptions", {}).get("en", {}).get("value", ""),
                "enwiki": ent.get("sitelinks", {}).get("enwiki", {}).get("title", "").replace(" ", "_"),
            }
        time.sleep(0.15)

    dbr_status: Dict[str, Dict[str, Any]] = {}
    dbr_error: str | None = None
    if dbrs:
        vals = " ".join(
            f"<http://dbpedia.org/resource/{urllib.parse.quote(r, safe='()_,-.:')}>" for r in dbrs
        )
        query = (
            "PREFIX dbo: <http://dbpedia.org/ontology/>\n"
            "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
            "SELECT ?r ?redirect ?label WHERE {\n"
            f"  VALUES ?r {{ {vals} }}\n"
            "  OPTIONAL { ?r dbo:wikiPageRedirects ?redirect . }\n"
            '  OPTIONAL { ?r rdfs:label ?label . FILTER(LANG(?label) = "en") }\n'
            "}"
        )
        body = urllib.parse.urlencode({"query": query}).encode("utf-8")
        try:
            req = urllib.request.Request(
                DBP_SPARQL,
                data=body,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "application/sparql-results+json",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for b in data.get("results", {}).get("bindings", []):
                name = urllib.parse.unquote(b["r"]["value"].split("/resource/")[-1])
                rec = dbr_status.setdefault(name, {"exists": False, "redirect": "", "label_en": ""})
                if "redirect" in b:
                    rec["redirect"] = urllib.parse.unquote(b["redirect"]["value"].split("/resource/")[-1])
                    rec["exists"] = True
                if "label" in b:
                    rec["label_en"] = b["label"]["value"]
                    rec["exists"] = True
            for r in dbrs:
                dbr_status.setdefault(r, {"exists": False, "redirect": "", "label_en": ""})
        except Exception as exc:
            dbr_error = str(exc)

    wd_ok = sum(1 for v in wd_status.values() if v["exists"])
    dbr_ok = sum(1 for v in dbr_status.values() if v["exists"] and not v["redirect"])
    dbr_redir = sum(1 for v in dbr_status.values() if v["redirect"])
    return {
        "wikidata_checked": len(qids),
        "wikidata_exists": wd_ok,
        "wikidata_missing": [q for q, v in wd_status.items() if not v["exists"]],
        "dbpedia_checked": len(dbrs),
        "dbpedia_canonical_ok": dbr_ok,
        "dbpedia_redirects": {k: v["redirect"] for k, v in dbr_status.items() if v["redirect"]},
        "dbpedia_missing": [k for k, v in dbr_status.items() if not v["exists"]],
        "dbpedia_error": dbr_error,
        "wikidata_details": wd_status,
        "dbpedia_details": dbr_status,
    }


def merge_and_write(
    csv_path: Path = LOD_CSV_PATH,
    lod_ttl_path: Path = LOD_TTL_PATH,
    abox_csv_path: Path = ABOX_CSV_PATH,
    abox_extracted_path: Path = ABOX_EXTRACTED_PATH,
    abox_merged_path: Path = ABOX_MERGED_PATH,
    tbox_path: Path = TBOX_PATH,
    stats_path: Path = LOD_STATS_PATH,
) -> Tuple[List[str], Dict[str, Any]]:
    """Build ontology/lod_links.ttl, merge with CSV + Extracted A-Box, and validate."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    base_abox = create_bound_graph()
    base_abox.parse(str(abox_csv_path), format="turtle")
    if abox_extracted_path.exists():
        ext_g = Graph().parse(str(abox_extracted_path), format="turtle")
        for triple in ext_g:
            base_abox.add(triple)

    lod_graph, lod_errors, lod_stats = build_lod_graph(csv_path=csv_path, reference_abox=base_abox)
    if lod_errors:
        return lod_errors, lod_stats

    header = (
        "# =============================================================================\n"
        "# Stage 3 Linked Open Data (LOD) Entity Linking\n"
        "# Predikat: owl:sameAs (identitas 1-ke-1) & rdfs:seeAlso (referensi spasial)\n"
        "# Target  : Wikidata (wd:Q-ID) & DBpedia (dbr:Resource)\n"
        "# Sumber  : data/structured/lod_links.csv (dihasilkan oleh src/lod/link_entities.py)\n"
        "# =============================================================================\n\n"
    )
    turtle_body = lod_graph.serialize(format="turtle")
    lod_ttl_path.write_text(header + turtle_body, encoding="utf-8")

    # Re-parse standalone LOD file to guarantee valid Turtle syntax
    Graph().parse(str(lod_ttl_path), format="turtle")

    # Idempotent merge: strip any prior owl:sameAs before adding fresh lod_graph
    merged = create_bound_graph()
    for s, p, o in base_abox:
        if p == OWL.sameAs:
            continue
        merged.add((s, p, o))
    for triple in lod_graph:
        merged.add(triple)

    merged.serialize(destination=str(abox_merged_path), format="turtle")
    Graph().parse(str(abox_merged_path), format="turtle")

    val_errors, val_stats = validate_stage2_abox(tbox_path=tbox_path, abox_path=abox_merged_path)
    combined_stats = {**lod_stats, "validation_stats": val_stats}
    stats_path.write_text(json.dumps(combined_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return val_errors, combined_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 LOD Entity Linking (owl:sameAs -> Wikidata/DBpedia)")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verifikasi live seluruh URI Wikidata & DBpedia melalui API/SPARQL (butuh internet).",
    )
    args = parser.parse_args()

    errors, stats = merge_and_write()
    print("=== RINGKASAN PENAUTAN ENTITAS LOD (TAHAP 3) ===")
    print(f"Total baris katalog entitas : {stats['total_catalog_rows']}")
    print(f"Entitas tertaut owl:sameAs  : {stats['entities_linked_sameAs']}")
    print(f"Entitas tertaut rdfs:seeAlso: {stats['entities_linked_seeAlso']}")
    print(f"Entitas belum ada di LOD    : {stats['entities_unmapped']}")
    print(
        f"Total triple owl:sameAs     : {stats['sameAs_triples_total']} "
        f"(Wikidata={stats['sameAs_wikidata_triples']}, DBpedia={stats['sameAs_dbpedia_triples']})"
    )
    print(
        f"Total triple rdfs:seeAlso   : {stats['seeAlso_triples_total']} "
        f"(Wikidata={stats['seeAlso_wikidata_triples']}, DBpedia={stats['seeAlso_dbpedia_triples']})"
    )
    print(f"Output LOD standalone       : {LOD_TTL_PATH} ({stats['total_lod_triples']} triples)")
    if "validation_stats" in stats:
        vs = stats["validation_stats"]
        print(f"Output A-Box gabungan       : {ABOX_MERGED_PATH} ({vs['abox_triples']} triples)")
        print(f"Konflik owl:sameAs          : {vs.get('sameas_collisions', 0)}")
        print(f"Pelanggaran Functional      : {vs.get('functional_violations', 0)}")
        print(f"Kebocoran Tahap 4           : {vs.get('stage4_leakage', 0)}")

    print("\nRincian entitas owl:sameAs per kategori:")
    for cat, cnt in stats.get("sameAs_by_category", {}).items():
        print(f"  - {cat:22s}: {cnt}")

    if errors:
        print(f"\n[GAGAL VALIDASI] {len(errors)} kesalahan:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)
    print("\n[VALIDASI SUKSES] lod_links.ttl & data_abox.ttl bersih (0 kesalahan logika).")

    if args.verify:
        print("\n[LIVE VERIFY] Mengecek URI ke Wikidata API & DBpedia SPARQL...")
        report = verify_external_links()
        out_log = OUTPUTS_DIR / "lod_verification_log.json"
        out_log.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Wikidata : {report['wikidata_exists']}/{report['wikidata_checked']} valid")
        if report["wikidata_missing"]:
            print(f"  Wikidata MISSING: {report['wikidata_missing']}")
        if report["dbpedia_error"]:
            print(f"  DBpedia  : [WARN] {report['dbpedia_error']}")
        else:
            print(
                f"  DBpedia  : {report['dbpedia_canonical_ok']}/{report['dbpedia_checked']} kanonik "
                f"(redirects={len(report['dbpedia_redirects'])}, missing={len(report['dbpedia_missing'])})"
            )
            if report["dbpedia_redirects"]:
                print(f"  DBpedia REDIRECTS: {report['dbpedia_redirects']}")
            if report["dbpedia_missing"]:
                print(f"  DBpedia MISSING  : {report['dbpedia_missing']}")
        print(f"  Log disimpan di: {out_log}")


if __name__ == "__main__":
    main()
