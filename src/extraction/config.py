"""Centralized configuration for Stage 2 Knowledge Extraction."""

from __future__ import annotations

from pathlib import Path
from rdflib import Namespace

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
DATA_STRUCTURED_DIR = DATA_DIR / "structured"
LOD_CSV_PATH = DATA_STRUCTURED_DIR / "lod_links.csv"
CORPUS_PATH = DATA_DIR / "corpus_raw" / "conservation_corpus.json"
EVAL_PATH = DATA_DIR / "eval" / "gold_ner_er.json"

ONTOLOGY_DIR = PROJECT_ROOT / "ontology"
TBOX_PATH = ONTOLOGY_DIR / "ontology_tbox.ttl"
ABOX_CSV_PATH = ONTOLOGY_DIR / "data_abox_csv.ttl"
ABOX_EXTRACTED_PATH = ONTOLOGY_DIR / "data_abox_extracted.ttl"
LOD_TTL_PATH = ONTOLOGY_DIR / "lod_links.ttl"
ABOX_MERGED_PATH = ONTOLOGY_DIR / "data_abox.ttl"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
NER_LOG_PATH = OUTPUTS_DIR / "ner_test_log.json"
ER_LOG_PATH = OUTPUTS_DIR / "er_similarity_log.csv"
EXTRACTED_TRIPLES_LOG_PATH = OUTPUTS_DIR / "extracted_triples_log.json"
EVAL_METRICS_PATH = OUTPUTS_DIR / "eval_metrics.json"
LOD_STATS_PATH = OUTPUTS_DIR / "lod_stats.json"

BASE_URI = "http://example.org/konservasi"
EX = Namespace(f"{BASE_URI}#")
SCHEMA = Namespace("https://schema.org/")
WD = Namespace("http://www.wikidata.org/entity/")
DBR = Namespace("http://dbpedia.org/resource/")

SPACY_MODEL = "en_core_web_lg"
TRANSFORMER_NER_MODEL = "cahya/bert-base-indonesian-NER"
SBERT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Cosine similarity thresholds calibrated for multilingual SBERT entity & relation resolution
ER_THRESHOLD = 0.85
RE_THRESHOLD = 0.48
