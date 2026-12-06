"""Hybrid NLP extraction pipeline using spaCy + Indonesian BERT NER + domain rules."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

from .config import DATA_STRUCTURED_DIR, SPACY_MODEL, TRANSFORMER_NER_MODEL

DOMAIN_LABELS = {
    "TAXON",
    "PROTECTED_AREA",
    "THREAT",
    "CONSERVATION_STATUS",
    "LEGAL_INSTRUMENT",
    "POPULATION_NUMBER",
    "YEAR",
}

if not Doc.has_extension("transformer_ner"):
    Doc.set_extension("transformer_ner", default=[])

_NER_PIPELINE_CACHE: Dict[str, Any] = {}


def _get_hf_ner(model_name: str):
    """Load and cache the HuggingFace token-classification pipeline."""
    if model_name not in _NER_PIPELINE_CACHE:
        try:
            tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            mdl = AutoModelForTokenClassification.from_pretrained(model_name, local_files_only=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(model_name)
            mdl = AutoModelForTokenClassification.from_pretrained(model_name)
        _NER_PIPELINE_CACHE[model_name] = pipeline(
            "token-classification",
            model=mdl,
            tokenizer=tok,
            aggregation_strategy="simple",
            device=-1,
        )
    return _NER_PIPELINE_CACHE[model_name]


@Language.component("indobert_ner")
def indobert_ner_component(doc: Doc) -> Doc:
    """Run Indonesian BERT Transformer NER and store raw entities on doc._.transformer_ner."""
    hf_ner = _get_hf_ner(TRANSFORMER_NER_MODEL)
    raw_hits = hf_ner(doc.text)
    parsed_hits: List[Dict[str, Any]] = []
    new_ents: List[Span] = []

    allowed_transformer_labels = {"PER", "ORG", "LOC", "GPE"}

    for hit in raw_hits:
        start_c = int(hit["start"])
        end_c = int(hit["end"])
        label = str(hit.get("entity_group") or hit.get("entity") or "MISC")
        score = float(hit.get("score", 0.0))
        mention_txt = doc.text[start_c:end_c].strip()
        parsed_hits.append(
            {
                "text": mention_txt,
                "start": start_c,
                "end": end_c,
                "label": label,
                "score": round(score, 4),
            }
        )
        # Keep only proper-noun entity tags from Transformer NER (ignore CRD/DAT/common lowercase nouns)
        if label not in allowed_transformer_labels:
            continue
        if not mention_txt or mention_txt.islower():
            continue
        span = doc.char_span(start_c, end_c, label=label, alignment_mode="expand")
        if span is not None and span.text.strip():
            new_ents.append(span)

    doc._.transformer_ner = parsed_hits
    doc.ents = _merge_non_overlapping_spans(list(doc.ents) + new_ents)
    return doc


def _merge_non_overlapping_spans(spans: List[Span]) -> Tuple[Span, ...]:
    """Resolve overlapping spans by prioritizing domain labels, then span length."""
    def priority(sp: Span) -> Tuple[int, int, int]:
        is_domain = 1 if sp.label_ in DOMAIN_LABELS else 0
        return (is_domain, len(sp.text), -sp.start)

    ordered = sorted(spans, key=priority, reverse=True)
    accepted: List[Span] = []
    used_tokens = set()
    for sp in ordered:
        tok_range = set(range(sp.start, sp.end))
        if tok_range & used_tokens:
            continue
        accepted.append(sp)
        used_tokens.update(tok_range)

    accepted.sort(key=lambda s: s.start)
    return tuple(accepted)


def _load_domain_terms(structured_dir: Path) -> List[Dict[str, Any]]:
    """Build EntityRuler patterns from structured Stage 1 CSV search_terms."""
    patterns: List[Dict[str, Any]] = []
    file_label_map = [
        ("species.csv", "TAXON"),
        ("threats.csv", "THREAT"),
        ("protected_areas.csv", "PROTECTED_AREA"),
    ]
    for fname, label in file_label_map:
        fpath = structured_dir / fname
        if not fpath.exists():
            continue
        with open(fpath, mode="r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                raw_terms = (row.get("search_terms") or "").split("|")
                candidates = set()
                for t in raw_terms:
                    t_clean = t.strip()
                    if len(t_clean) >= 3:
                        candidates.add(t_clean)
                for field in ("nama_ilmiah", "nama_indonesia", "nama", "label_id"):
                    val = (row.get(field) or "").strip()
                    if len(val) >= 3:
                        candidates.add(val)

                for term in candidates:
                    # Skip overly generic short abbreviations that collide in prose
                    if term.lower() in {"ora", "cr", "en", "vu", "nt", "lc"}:
                        continue
                    toks = term.split()
                    pat = [{"LOWER": tok.lower()} for tok in toks]
                    patterns.append({"label": label, "pattern": pat})
    return patterns


def _build_regex_patterns() -> List[Tuple[str, re.Pattern[str]]]:
    """Regex patterns for legal instruments, conservation statuses, areas, and wildlife cues."""
    return [
        (
            "LEGAL_INSTRUMENT",
            re.compile(
                r"\b(?:UU\s+No\.?\s*\d+\s+Tahun\s+\d{4}|PP\s+No\.?\s*\d+\s+Tahun\s+\d{4}|"
                r"Permen\s+LHK\s+(?:No\.?\s*)?P\.\d+(?:/[A-Z0-9.]+)?/\d{4}|"
                r"Kepmen\s+KP\s+No\.?\s*\d+/[A-Z-]+/\d{4})\b",
                re.IGNORECASE,
            ),
        ),
        (
            "CONSERVATION_STATUS",
            re.compile(
                r"\b(?:Critically\s+Endangered|Least\s+Concern|Near\s+Threatened|"
                r"Extinct\s+in\s+the\s+Wild|Data\s+Deficient|Endangered|Vulnerable|"
                r"(?:Apendiks|Appendix)\s+(?:III|II|I)(?:\s+CITES)?|"
                r"CITES\s+(?:Appendix|Apendiks)\s+(?:III|II|I))\b",
                re.IGNORECASE,
            ),
        ),
        (
            "PROTECTED_AREA",
            re.compile(
                r"\b(?:Taman\s+Nasional\s+[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3}|"
                r"TN\s+[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2}|"
                r"KKP\s+(?:Kepulauan\s+)?[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2}|"
                r"Kepulauan\s+Raja\s+Ampat)\b"
            ),
        ),
        (
            "TAXON",
            re.compile(
                r"\b(?:Cenderawasih|Burung|Anoa|Babirusa|Bekantan|Tarsius|Pesut|Kakatua|Elang)\s+"
                r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b"
            ),
        ),
        (
            "POPULATION_NUMBER",
            re.compile(r"\b\d+(?:\s*[-–]\s*\d+)?\s+(?:individu|ekor)\b", re.IGNORECASE),
        ),
        (
            "YEAR",
            re.compile(r"\b(?:19\d{2}|20[0-3]\d)\b"),
        ),
    ]


_REGEX_PATTERNS = _build_regex_patterns()


@Language.component("conservation_regex_ner")
def conservation_regex_ner_component(doc: Doc) -> Doc:
    """Apply domain regex NER and merge cleanly with existing entities."""
    regex_spans: List[Span] = []
    for label, pat in _REGEX_PATTERNS:
        for m in pat.finditer(doc.text):
            span = doc.char_span(m.start(), m.end(), label=label, alignment_mode="contract")
            if span is None:
                span = doc.char_span(m.start(), m.end(), label=label, alignment_mode="expand")
            if span is not None and span.text.strip():
                regex_spans.append(span)
    doc.ents = _merge_non_overlapping_spans(list(doc.ents) + regex_spans)
    return doc


def build_ner_nlp(structured_dir: Optional[Path] = None) -> Language:
    """Construct the spaCy + EntityRuler + IndoBERT NER + domain regex pipeline."""
    sdir = structured_dir or DATA_STRUCTURED_DIR
    nlp = spacy.load(SPACY_MODEL)

    # Split trailing period on Roman numerals (e.g., "CITES Appendix I.")
    for roman in ("I", "II", "III"):
        nlp.tokenizer.add_special_case(f"{roman}.", [{"ORTH": roman}, {"ORTH": "."}])

    # Clear base English statistical NER so domain + Indonesian BERT NER stay clean
    if "ner" in nlp.pipe_names:
        nlp.remove_pipe("ner")

    ruler = nlp.add_pipe("entity_ruler", config={"overwrite_ents": True})
    ruler.add_patterns(_load_domain_terms(sdir))
    nlp.add_pipe("conservation_regex_ner", after="entity_ruler")
    nlp.add_pipe("indobert_ner", last=True)
    return nlp


def extract_document(nlp: Language, text: str) -> Dict[str, Any]:
    """Run full tokenization, dependency parsing, and NER on a single text."""
    doc = nlp(text)
    tokens = [
        {
            "text": tok.text,
            "lemma": tok.lemma_,
            "pos": tok.pos_,
            "dep": tok.dep_,
            "head": tok.head.text,
        }
        for tok in doc
    ]
    entities = [
        {
            "text": ent.text,
            "label": ent.label_,
            "start_char": ent.start_char,
            "end_char": ent.end_char,
            "sent_idx": next((idx for idx, s in enumerate(doc.sents) if ent.start >= s.start and ent.end <= s.end), 0),
        }
        for ent in doc.ents
    ]
    sentences = [s.text.strip() for s in doc.sents]
    return {
        "text": text,
        "sentences": sentences,
        "tokens": tokens,
        "transformer_raw_entities": list(doc._.transformer_ner),
        "entities": entities,
        "_doc": doc,
    }
