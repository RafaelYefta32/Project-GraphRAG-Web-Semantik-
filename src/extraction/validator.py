"""Stage 2 validator checking T-Box consistency, FunctionalProperty, and zero Stage 4 leakage."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from .build_tbox_abox import validate_kg
from .config import ABOX_MERGED_PATH, DBR, EX, TBOX_PATH, WD

STAGE4_INFERRED_VOCAB = {
    EX.ThreatenedTaxon,
    EX.UrgentConservationPriorityTaxon,
    EX.TradeSensitiveTaxon,
    EX.PriorityProtectedArea,
    EX.criticallyThreatenedBy,
    EX.potentialConflictWith,
}


def validate_stage2_abox(
    tbox_path: Path = TBOX_PATH,
    abox_path: Path = ABOX_MERGED_PATH,
) -> Tuple[List[str], Dict[str, int]]:
    """Run Stage 1 logical checks plus Stage 2 FunctionalProperty & zero-Stage-4 checks."""
    tbox = Graph().parse(str(tbox_path), format="turtle")
    abox = Graph().parse(str(abox_path), format="turtle")

    errors, stats = validate_kg(tbox, abox)

    # 1. Check owl:FunctionalProperty uniqueness on A-Box individuals
    func_props = {
        p for p in tbox.subjects(RDF.type, OWL.FunctionalProperty) if isinstance(p, URIRef)
    }
    func_violations = 0
    for prop in func_props:
        subjects = set(abox.subjects(prop, None))
        for subj in subjects:
            vals = list(abox.objects(subj, prop))
            if len(vals) > 1:
                func_violations += 1
                errors.append(
                    f"Pelanggaran FunctionalProperty {prop} pada {subj}: {len(vals)} nilai ({vals})."
                )

    # 2. Ensure Stage 4 inferred classes/properties are not hardcoded into data_abox.ttl
    stage4_hits = 0
    for s, p, o in abox:
        for term in (s, p, o):
            if term in STAGE4_INFERRED_VOCAB:
                stage4_hits += 1
                errors.append(
                    f"Terdeteksi kosakata inferensi Tahap 4 ({term}) di A-Box mentah ({s}, {p}, {o})."
                )

    # 3. Validate Stage 3 owl:sameAs LOD links (valid subject & URI, zero cross-entity collisions)
    known_individuals: Set[URIRef] = {
        s for s in abox.subjects(RDF.type, OWL.NamedIndividual) if isinstance(s, URIRef)
    }
    sameas_targets: Dict[URIRef, Set[URIRef]] = defaultdict(set)
    sameas_subjects: Set[URIRef] = set()
    sameas_cnt = 0
    for s, _, o in abox.triples((None, OWL.sameAs, None)):
        sameas_cnt += 1
        if not isinstance(s, URIRef) or s not in known_individuals:
            errors.append(f"Subjek owl:sameAs tidak terdaftar sebagai owl:NamedIndividual: {s}.")
            continue
        if not isinstance(o, URIRef) or not (
            str(o).startswith(str(WD)) or str(o).startswith(str(DBR))
        ):
            errors.append(f"Objek owl:sameAs bukan URI Wikidata/DBpedia yang valid: ({s}, owl:sameAs, {o}).")
            continue
        sameas_subjects.add(s)
        sameas_targets[o].add(s)

    sameas_collisions = 0
    for ext_uri, subjs in sameas_targets.items():
        if len(subjs) > 1:
            sameas_collisions += 1
            errors.append(
                f"Kolisi owl:sameAs: {ext_uri} dipakai oleh >1 individu lokal ({sorted(str(x) for x in subjs)})."
            )

    seealso_cnt = sum(
        1
        for _, _, o in abox.triples((None, RDFS.seeAlso, None))
        if isinstance(o, URIRef) and (str(o).startswith(str(WD)) or str(o).startswith(str(DBR)))
    )

    stats["functional_violations"] = func_violations
    stats["stage4_leakage"] = stage4_hits
    stats["sameas_triples"] = sameas_cnt
    stats["sameas_individuals"] = len(sameas_subjects)
    stats["sameas_collisions"] = sameas_collisions
    stats["seealso_lod_triples"] = seealso_cnt
    return errors, stats
