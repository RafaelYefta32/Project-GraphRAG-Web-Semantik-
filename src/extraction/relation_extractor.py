"""SBERT + dependency-aware Relation Extraction aligned with T-Box domain/range."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from rdflib import URIRef
from sentence_transformers import SentenceTransformer
from spacy.tokens import Doc

from .config import EX, RE_THRESHOLD, SBERT_MODEL
from .entity_resolver import SbertEntityResolver


@dataclass(frozen=True)
class PredicateSpec:
    uri: URIRef
    prefixed_uri: str
    domain_class: str
    range_class: str
    prototypes: Tuple[str, ...]


PREDICATE_SPECS: List[PredicateSpec] = [
    PredicateSpec(
        uri=EX.threatenedBy,
        prefixed_uri="ex:threatenedBy",
        domain_class="ex:Taxon",
        range_class="ex:Threat",
        prototypes=(
            "terancam oleh",
            "menghadapi ancaman",
            "tertekan oleh",
            "diancam oleh",
            "akibat",
            "threatened by",
        ),
    ),
    PredicateSpec(
        uri=EX.soleWildPopulationIn,
        prefixed_uri="ex:soleWildPopulationIn",
        domain_class="ex:Taxon",
        range_class="ex:ProtectedArea",
        prototypes=(
            "satu-satunya populasi liar bertahan hidup di",
            "satu-satunya populasi liar berada di",
            "hanya ditemukan di",
            "sole wild population in",
        ),
    ),
    PredicateSpec(
        uri=EX.occursIn,
        prefixed_uri="ex:occursIn",
        domain_class="ex:Taxon",
        range_class="ex:ProtectedArea",
        prototypes=(
            "ditemukan di",
            "hidup di",
            "berhabitat di",
            "bertahan hidup di",
            "di",
            "occurs in",
            "lives in",
        ),
    ),
    PredicateSpec(
        uri=EX.hasCurrentIUCNStatus,
        prefixed_uri="ex:hasCurrentIUCNStatus",
        domain_class="ex:Taxon",
        range_class="ex:IUCNRedListCategory",
        prototypes=(
            "berstatus",
            "memiliki status",
            "dengan status",
            "status konservasi",
            "ditetapkan sebagai",
            "has current IUCN status",
        ),
    ),
    PredicateSpec(
        uri=EX.listedInCITES,
        prefixed_uri="ex:listedInCITES",
        domain_class="ex:Taxon",
        range_class="ex:CITESAppendix",
        prototypes=(
            "terdaftar dalam",
            "tercatat dalam",
            "masuk daftar",
            "listed in CITES",
        ),
    ),
    PredicateSpec(
        uri=EX.protectedBy,
        prefixed_uri="ex:protectedBy",
        domain_class="ex:Taxon",
        range_class="ex:LegalInstrument",
        prototypes=(
            "dilindungi oleh",
            "diatur oleh",
            "perlindungan berdasarkan",
            "protected by",
        ),
    ),
]


class SbertRelationExtractor:
    """Extract and validate (Subject, Predicate, Object) triples using spaCy + SBERT."""

    def __init__(
        self,
        resolver: SbertEntityResolver,
        model: Optional[SentenceTransformer] = None,
        threshold: float = RE_THRESHOLD,
    ) -> None:
        self.resolver = resolver
        self.threshold = threshold
        if model is not None:
            self.model = model
        else:
            try:
                self.model = SentenceTransformer(SBERT_MODEL, local_files_only=True)
            except Exception:
                self.model = SentenceTransformer(SBERT_MODEL)

        # Precompute normalized embeddings for all predicate prototypes
        self.proto_entries: List[Tuple[PredicateSpec, str]] = []
        for spec in PREDICATE_SPECS:
            for p in spec.prototypes:
                self.proto_entries.append((spec, p))

        self.proto_embeddings: np.ndarray = self.model.encode(
            [p for _, p in self.proto_entries],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    @staticmethod
    def _extract_relation_phrase(
        sent_text: str,
        sent_start_char: int,
        subj_ent: Dict[str, Any],
        obj_ent: Dict[str, Any],
        all_sent_ents: List[Dict[str, Any]],
    ) -> str:
        """Build a clean predicate phrase between subject and object within the sentence."""
        s_start = subj_ent["start_char"] - sent_start_char
        s_end = subj_ent["end_char"] - sent_start_char
        o_start = obj_ent["start_char"] - sent_start_char
        o_end = obj_ent["end_char"] - sent_start_char

        # Determine text window between subject and object (handling preposed location clauses)
        if s_end <= o_start:
            between_ents = [
                e for e in all_sent_ents
                if e is not subj_ent and e is not obj_ent
                and (e["start_char"] - sent_start_char) >= s_end
                and (e["end_char"] - sent_start_char) <= o_start
            ]
            if between_ents:
                last_mid = max(between_ents, key=lambda e: e["end_char"])
                after_mid = sent_text[(last_mid["end_char"] - sent_start_char):o_start]
                after_clean = re.sub(r"[^\w\s]", " ", after_mid).strip().lower()
                # If only a coordinator separates coordinated objects (e.g. "A dan B"),
                # fall back to the governing predicate before the first intermediate entity.
                if after_clean in {"", "dan", "serta", "atau", "maupun"}:
                    first_mid = min(between_ents, key=lambda e: e["start_char"])
                    raw_between = sent_text[s_end:(first_mid["start_char"] - sent_start_char)]
                else:
                    raw_between = after_mid
            else:
                raw_between = sent_text[s_end:o_start]
            phrase = re.sub(r"\s+", " ", raw_between).strip()
        else:
            # Example: "Di kawasan TN Gunung Leuser, mawas sumatera..."
            raw_between = sent_text[max(0, o_start - 25):o_start]
            phrase = re.sub(r"\s+", " ", raw_between).strip()

        # If a clause conjunction still splits two clauses (e.g. "A dan terancam oleh B"), take trailing part
        clause_parts = re.split(r"\b(?:dan|serta|namun|sedangkan|tetapi|sehingga)\b|[,;]", phrase, flags=re.IGNORECASE)
        non_empty_parts = [p.strip() for p in clause_parts if p.strip()]
        if non_empty_parts:
            last_part = non_empty_parts[-1]
            if last_part.lower() not in {"juga", "turut", "masih", "tetap", "kini"}:
                phrase = last_part
            else:
                phrase = non_empty_parts[0]

        # Trim stray leading/trailing non-word punctuation
        phrase = re.sub(r"^[^\w]+|[^\w]+$", "", phrase).strip()
        return phrase if phrase else "berhubungan dengan"

    def _match_predicate(
        self,
        phrase: str,
        subj_types: Set[str],
        obj_types: Set[str],
    ) -> Optional[Tuple[PredicateSpec, str, float]]:
        """Select the highest-scoring compatible T-Box predicate using SBERT Cosine Similarity."""
        compatible_indices = [
            idx
            for idx, (spec, _) in enumerate(self.proto_entries)
            if spec.domain_class in subj_types and spec.range_class in obj_types
        ]
        if not compatible_indices:
            return None

        q_vec = self.model.encode(
            [phrase.lower()],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        sims = self.proto_embeddings[compatible_indices] @ q_vec

        # Aggregate best score per predicate URI
        best_per_pred: Dict[str, Tuple[float, PredicateSpec, str]] = {}
        for local_i, sim in enumerate(sims):
            spec, proto = self.proto_entries[compatible_indices[local_i]]
            score = float(sim)
            if phrase.lower() == proto.lower():
                score = max(score, 1.0)
            prev = best_per_pred.get(spec.prefixed_uri)
            if prev is None or score > prev[0]:
                best_per_pred[spec.prefixed_uri] = (score, spec, proto)

        ranked = sorted(best_per_pred.values(), key=lambda x: x[0], reverse=True)
        top_score, top_spec, top_proto = ranked[0]
        if top_score < self.threshold:
            return None
        return top_spec, top_proto, round(top_score, 4)

    def extract_relations(
        self,
        doc: Doc,
        resolved_entities: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Extract validated RDF triples from resolved entities per sentence."""
        triples: List[Dict[str, Any]] = []
        seen_keys: Set[Tuple[str, str, str]] = set()

        sents = list(doc.sents)
        for sent_idx, sent in enumerate(sents):
            sent_ents = [
                e for e in resolved_entities
                if e.get("sent_idx") == sent_idx and e.get("status") == "RESOLVED"
            ]
            if len(sent_ents) < 2:
                continue

            taxa = [e for e in sent_ents if "ex:Taxon" in set(e.get("rdf_types", []))]
            if not taxa:
                continue

            non_taxa = [e for e in sent_ents if "ex:Taxon" not in set(e.get("rdf_types", []))]
            for obj in non_taxa:
                # Pair with nearest preceding taxon in the same sentence, else nearest taxon
                preceding_taxa = [t for t in taxa if t["end_char"] <= obj["start_char"]]
                if preceding_taxa:
                    subj = max(preceding_taxa, key=lambda t: t["end_char"])
                else:
                    subj = min(taxa, key=lambda t: abs(t["start_char"] - obj["end_char"]))

                phrase = self._extract_relation_phrase(
                    sent.text,
                    sent.start_char,
                    subj,
                    obj,
                    sent_ents,
                )
                matched = self._match_predicate(
                    phrase,
                    set(subj.get("rdf_types", [])),
                    set(obj.get("rdf_types", [])),
                )
                if matched is None:
                    continue

                spec, matched_proto, score = matched
                key = (subj["prefixed_uri"], spec.prefixed_uri, obj["prefixed_uri"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                triples.append(
                    {
                        "sentence": sent.text.strip(),
                        "subject_mention": subj["mention"],
                        "subject_uri": subj["prefixed_uri"],
                        "predicate_uri": spec.prefixed_uri,
                        "object_mention": obj["mention"],
                        "object_uri": obj["prefixed_uri"],
                        "relation_phrase": phrase,
                        "matched_prototype": matched_proto,
                        "similarity_score": score,
                    }
                )
        return triples
