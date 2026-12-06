"""SBERT + Cosine Similarity Entity Resolution against T-Box/A-Box search_terms."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS
from sentence_transformers import SentenceTransformer

from .config import ABOX_CSV_PATH, ER_THRESHOLD, EX, SBERT_MODEL, TBOX_PATH

LABEL_TO_TBOX_CLASS: Dict[str, URIRef] = {
    "TAXON": EX.Taxon,
    "PROTECTED_AREA": EX.ProtectedArea,
    "THREAT": EX.Threat,
    "CONSERVATION_STATUS": EX.ConservationStatus,
    "LEGAL_INSTRUMENT": EX.LegalInstrument,
    "GPE": EX.Province,
    "LOC": EX.Province,
    "ORG": EX.Organization,
}

GEO_PREFIX_RE = re.compile(
    r"^(?:taman\s+nasional|tn|kawasan\s+konservasi\s+perairan|kkp|kepulauan|pulau|provinsi)\s+",
    re.IGNORECASE,
)


def _strip_geo_prefix(text: str) -> str:
    """Strip generic administrative/geographic prefixes to isolate the distinctive proper name."""
    stripped = text.strip()
    while True:
        nxt = GEO_PREFIX_RE.sub("", stripped).strip()
        if nxt == stripped or not nxt:
            break
        stripped = nxt
    return stripped


@dataclass
class ReferenceTerm:
    """Single canonical URI paired with one indexed label or search_term."""

    uri: URIRef
    prefixed_uri: str
    term: str
    primary_label: str
    rdf_types: Set[URIRef]


class SbertEntityResolver:
    """Resolve raw entity mentions to canonical T-Box/A-Box URIs via SBERT Cosine Similarity."""

    def __init__(
        self,
        tbox_path: Path = TBOX_PATH,
        abox_path: Path = ABOX_CSV_PATH,
        model_name: str = SBERT_MODEL,
        default_threshold: float = ER_THRESHOLD,
    ) -> None:
        self.default_threshold = default_threshold
        self.tbox = Graph().parse(str(tbox_path), format="turtle")
        self.abox = Graph().parse(str(abox_path), format="turtle")
        self.ancestors_map = self._build_class_ancestors()
        self.references: List[ReferenceTerm] = self._load_reference_terms()

        try:
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(model_name)

        term_texts = [r.term.lower() for r in self.references]
        self.ref_embeddings: np.ndarray = self.model.encode(
            term_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        core_texts = [_strip_geo_prefix(r.term).lower() for r in self.references]
        self.ref_core_embeddings: np.ndarray = self.model.encode(
            core_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def _build_class_ancestors(self) -> Dict[URIRef, Set[URIRef]]:
        sub_map: Dict[URIRef, Set[URIRef]] = defaultdict(set)
        for c, _, p in self.tbox.triples((None, RDFS.subClassOf, None)):
            if isinstance(c, URIRef) and isinstance(p, URIRef):
                sub_map[c].add(p)

        ancestors: Dict[URIRef, Set[URIRef]] = {}
        classes = {c for c in self.tbox.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)}
        for cls in classes:
            seen: Set[URIRef] = {cls}
            stack = list(sub_map.get(cls, ()))
            while stack:
                cur = stack.pop()
                if cur not in seen:
                    seen.add(cur)
                    stack.extend(sub_map.get(cur, ()))
            ancestors[cls] = seen
        return ancestors

    def _load_reference_terms(self) -> List[ReferenceTerm]:
        refs: List[ReferenceTerm] = []
        individuals = {
            s for s in self.abox.subjects(RDF.type, OWL.NamedIndividual) if isinstance(s, URIRef)
        }
        for ind in sorted(individuals, key=str):
            direct_types = {
                o for o in self.abox.objects(ind, RDF.type)
                if isinstance(o, URIRef) and o != OWL.NamedIndividual
            }
            all_types: Set[URIRef] = set()
            for dt in direct_types:
                all_types.update(self.ancestors_map.get(dt, {dt}))

            labels_id = [str(o) for o in self.abox.objects(ind, RDFS.label) if getattr(o, "language", None) == "id"]
            labels_any = [str(o) for o in self.abox.objects(ind, RDFS.label)]
            primary_label = labels_id[0] if labels_id else (labels_any[0] if labels_any else self._to_prefixed(ind))

            vocab_terms: Set[str] = set()
            for o in self.abox.objects(ind, EX.search_terms):
                t = str(o).strip()
                if t:
                    vocab_terms.add(t)
            for pred in (EX.commonNameId, EX.scientificName, EX.areaNameId, EX.instrumentTitle):
                for o in self.abox.objects(ind, pred):
                    t = str(o).strip()
                    if t:
                        vocab_terms.add(t)

            if not vocab_terms:
                continue

            pref = self._to_prefixed(ind)
            for t in sorted(vocab_terms):
                refs.append(
                    ReferenceTerm(
                        uri=ind,
                        prefixed_uri=pref,
                        term=t,
                        primary_label=primary_label,
                        rdf_types=all_types,
                    )
                )
        return refs

    @staticmethod
    def _to_prefixed(uri: URIRef) -> str:
        s = str(uri)
        ex_base = str(EX)
        if s.startswith(ex_base):
            return f"ex:{s[len(ex_base):]}"
        return s

    def resolve(
        self,
        mention: str,
        entity_label: Optional[str] = None,
        threshold: Optional[float] = None,
        top_k: int = 3,
    ) -> Dict[str, object]:
        """Resolve a mention to the best canonical URI if Cosine Similarity >= threshold."""
        th = self.default_threshold if threshold is None else threshold
        clean_mention = mention.strip()
        if not clean_mention:
            return {
                "mention": mention,
                "entity_label": entity_label,
                "status": "NEEDS_REVIEW",
                "uri": None,
                "prefixed_uri": None,
                "matched_term": None,
                "score": 0.0,
                "top_candidates": [],
            }

        target_class = LABEL_TO_TBOX_CLASS.get(entity_label or "")
        if target_class is not None:
            valid_indices = [i for i, r in enumerate(self.references) if target_class in r.rdf_types]
        else:
            valid_indices = list(range(len(self.references)))

        if not valid_indices:
            valid_indices = list(range(len(self.references)))

        query_vec = self.model.encode(
            [clean_mention.lower()],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]

        sub_embs = self.ref_embeddings[valid_indices]
        sims = sub_embs @ query_vec

        # For geographic/protected-area mentions, also compare stripped core proper names
        # so generic prefixes like "Taman Nasional" do not inflate similarity across distinct places.
        use_geo_core = entity_label in {"PROTECTED_AREA", "GPE", "LOC"} or bool(
            GEO_PREFIX_RE.match(clean_mention)
        )
        core_sims = None
        if use_geo_core:
            q_core = _strip_geo_prefix(clean_mention).lower()
            q_core_vec = self.model.encode(
                [q_core],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )[0]
            core_sims = self.ref_core_embeddings[valid_indices] @ q_core_vec

        # Aggregate max score per canonical URI
        best_per_uri: Dict[str, Tuple[float, ReferenceTerm]] = {}
        for local_pos, sim in enumerate(sims):
            ref = self.references[valid_indices[local_pos]]
            score = float(sim)
            if core_sims is not None and GEO_PREFIX_RE.match(clean_mention):
                core_score = float(core_sims[local_pos])
                score = 0.25 * score + 0.75 * core_score
            # Exact normalized string match guard ensures unambiguous precision
            if clean_mention.lower() == ref.term.lower():
                score = max(score, 1.0)
            prev = best_per_uri.get(ref.prefixed_uri)
            if prev is None or score > prev[0]:
                best_per_uri[ref.prefixed_uri] = (score, ref)

        ranked = sorted(best_per_uri.values(), key=lambda x: x[0], reverse=True)
        top_candidates = [
            {
                "prefixed_uri": ref.prefixed_uri,
                "label": ref.primary_label,
                "matched_term": ref.term,
                "score": round(score, 4),
            }
            for score, ref in ranked[:top_k]
        ]

        best_score, best_ref = ranked[0]
        if best_score >= th:
            return {
                "mention": mention,
                "entity_label": entity_label,
                "status": "RESOLVED",
                "uri": str(best_ref.uri),
                "prefixed_uri": best_ref.prefixed_uri,
                "primary_label": best_ref.primary_label,
                "matched_term": best_ref.term,
                "score": round(best_score, 4),
                "rdf_types": sorted(self._to_prefixed(t) for t in best_ref.rdf_types),
                "top_candidates": top_candidates,
            }

        return {
            "mention": mention,
            "entity_label": entity_label,
            "status": "NEEDS_REVIEW",
            "uri": None,
            "prefixed_uri": None,
            "primary_label": None,
            "matched_term": best_ref.term,
            "score": round(best_score, 4),
            "rdf_types": [],
            "top_candidates": top_candidates,
        }
