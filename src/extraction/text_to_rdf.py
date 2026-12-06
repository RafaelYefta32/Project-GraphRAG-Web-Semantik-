"""Convert extracted entities & relations into clean RDF Turtle triples via rdflib."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, XSD

from .config import DBR, EX, SCHEMA, WD


def create_bound_graph() -> Graph:
    """Create an rdflib Graph bound to all standard project prefixes."""
    g = Graph()
    g.bind("ex", EX)
    g.bind("rdf", RDF)
    g.bind("rdfs", RDFS)
    g.bind("owl", OWL)
    g.bind("xsd", XSD)
    g.bind("schema", SCHEMA)
    g.bind("dcterms", DCTERMS)
    g.bind("wd", WD)
    g.bind("dbr", DBR)
    return g


def _from_prefixed(prefixed: str) -> URIRef:
    if prefixed.startswith("ex:"):
        return EX[prefixed[3:]]
    return URIRef(prefixed)


def _slug_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def triples_to_rdf_graph(
    extracted_triples: List[Dict[str, Any]],
    base_abox: Optional[Graph] = None,
    source_id: Optional[str] = None,
    doc_id: Optional[str] = None,
) -> Graph:
    """
    Build an rdflib.Graph from extracted triples while respecting owl:FunctionalProperty
    constraints (e.g., ex:hasCurrentIUCNStatus) and recording ex:EvidenceRecord provenance.
    """
    g = create_bound_graph()
    source_uri = EX[source_id] if source_id else None

    for idx, tr in enumerate(extracted_triples, start=1):
        subj = _from_prefixed(tr["subject_uri"])
        pred = _from_prefixed(tr["predicate_uri"])
        obj = _from_prefixed(tr["object_uri"])

        s_local = tr["subject_uri"].replace("ex:", "")
        o_local = tr["object_uri"].replace("ex:", "")
        tag = f"{doc_id or 'NLP'}_{idx:02d}_{_slug_hash(tr['sentence'])}"

        if pred == EX.hasCurrentIUCNStatus:
            # Respect FunctionalProperty: only emit direct ex:hasCurrentIUCNStatus if none exists
            existing = set()
            if base_abox is not None:
                existing.update(base_abox.objects(subj, EX.hasCurrentIUCNStatus))
            existing.update(g.objects(subj, EX.hasCurrentIUCNStatus))
            if not existing:
                g.add((subj, EX.hasCurrentIUCNStatus, obj))

            rec = EX[f"NLP_Assess_{tag}_{s_local}_{o_local}"]
            g.add((rec, RDF.type, EX.IUCNAssessment))
            g.add((rec, RDF.type, OWL.NamedIndividual))
            g.add((rec, RDFS.label, Literal(f"Ekstraksi status IUCN {s_local}: {o_local}", lang="id")))
            g.add((subj, EX.hasAssessment, rec))
            g.add((rec, EX.assessesTaxon, subj))
            g.add((rec, EX.assignsStatus, obj))
            g.add((rec, EX.verificationStatus, Literal("K")))
            if source_uri is not None:
                g.add((rec, EX.supportedBySource, source_uri))

        elif pred == EX.threatenedBy:
            g.add((subj, EX.threatenedBy, obj))
            rec = EX[f"NLP_ThreatRec_{tag}_{s_local}_{o_local}"]
            g.add((rec, RDF.type, EX.ThreatRecord))
            g.add((rec, RDF.type, OWL.NamedIndividual))
            g.add((rec, RDFS.label, Literal(f"Ekstraksi ancaman {o_local} pada {s_local}", lang="id")))
            g.add((subj, EX.hasThreatRecord, rec))
            g.add((rec, EX.aboutTaxon, subj))
            g.add((rec, EX.recordsThreat, obj))
            g.add((rec, EX.recordedRelationType, Literal("threatenedBy")))
            g.add((rec, EX.verificationStatus, Literal("K")))
            if source_uri is not None:
                g.add((rec, EX.supportedBySource, source_uri))

        elif pred in (EX.occursIn, EX.soleWildPopulationIn):
            g.add((subj, pred, obj))
            rec = EX[f"NLP_Occurrence_{tag}_{s_local}_{o_local}"]
            g.add((rec, RDF.type, EX.OccurrenceRecord))
            g.add((rec, RDF.type, OWL.NamedIndividual))
            g.add((rec, RDFS.label, Literal(f"Ekstraksi keberadaan {s_local} di {o_local}", lang="id")))
            g.add((subj, EX.hasOccurrenceRecord, rec))
            g.add((rec, EX.aboutTaxon, subj))
            g.add((rec, EX.recordsProtectedArea, obj))
            g.add((rec, EX.recordedRelationType, Literal(tr["predicate_uri"].replace("ex:", ""))))
            g.add((rec, EX.verificationStatus, Literal("K")))
            if source_uri is not None:
                g.add((rec, EX.supportedBySource, source_uri))

        elif pred in (EX.protectedBy, EX.listedInCITES):
            g.add((subj, pred, obj))
            rec = EX[f"NLP_LegalRec_{tag}_{s_local}_{o_local}"]
            g.add((rec, RDF.type, EX.LegalProtectionRecord))
            g.add((rec, RDF.type, OWL.NamedIndividual))
            g.add((rec, RDFS.label, Literal(f"Ekstraksi status hukum {s_local}: {o_local}", lang="id")))
            g.add((subj, EX.hasLegalProtectionRecord, rec))
            g.add((rec, EX.aboutTaxon, subj))
            if pred == EX.protectedBy:
                g.add((rec, EX.recordsLegalInstrument, obj))
                g.add((rec, EX.recordedRelationType, Literal("protectedBy")))
            else:
                g.add((rec, EX.recordsCITESAppendix, obj))
                g.add((rec, EX.recordedRelationType, Literal("listedInCITES")))
            g.add((rec, EX.verificationStatus, Literal("K")))
            if source_uri is not None:
                g.add((rec, EX.supportedBySource, source_uri))

    return g
