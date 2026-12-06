# GraphRAG Pengetahuan Konservasi & Taksonomi Satwa Terancam Punah

Capstone Project Mata Kuliah **IN264 Web Semantik** (Topik 16 — SDG 14 & SDG 15).

## Struktur Folder

- `data/structured/` — 11 dataset CSV Tahap 1 + `lod_links.csv` (pemetaan entitas ke Wikidata/DBpedia Tahap 3).
- `data/corpus_raw/` — Korpus teks mentah berita, laporan konservasi, dan regulasi.
- `data/eval/` — Dataset uji beranotasi untuk evaluasi NER, Entity Resolution, dan Relation Extraction.
- `ontology/` — `ontology_tbox.ttl` (skema T-Box), `lod_links.ttl` (triple `owl:sameAs` / `rdfs:seeAlso` LOD), dan `data_abox.ttl` (A-Box gabungan CSV + ekstraksi teks + LOD).
- `src/extraction/` — Pipeline ekstraksi pengetahuan Tahap 2 (spaCy + BERT Transformer NER + SBERT ER/RE + RDFLib + Validator).
- `src/lod/` — Modul penautan Linked Open Data Tahap 3 (`owl:sameAs` ke Wikidata `wd:Q-ID` & DBpedia `dbr:Resource`).
- `fuseki/` — Konfigurasi Apache Jena Fuseki TDB2 persisten + `arq:serviceAllowed` (`config.ttl`), starter (`start_fuseki.ps1`), 7 kueri SPARQL (`queries/*.rq`), Postman Collection (`Konservasi_Stage3_LOD.postman_collection.json`), dan helper CLI (`run_stage3_queries.py`).
- `outputs/` — Log pengujian NER, bukti skor Cosine Similarity SBERT, log ekstraksi triples, metrik evaluasi, dan statistik LOD (`lod_stats.json`).

## Setup Lingkungan

```powershell
# Jalankan dari root proyek
.\.venv\Scripts\python.exe -m src.extraction.run_pipeline
```

## Perintah Utama (Tahap 2)

1. **Jalankan pipeline penuh (CSV + Teks -> `ontology/data_abox.ttl` + validasi + log):**
   ```powershell
   .\.venv\Scripts\python.exe -m src.extraction.run_pipeline
   ```

2. **Jalankan evaluasi kuantitatif (Precision, Recall, F1, dan kalibrasi threshold SBERT):**
   ```powershell
   .\.venv\Scripts\python.exe -m src.extraction.evaluate
   ```

3. **Live Demo Milestone 2 (teks mentah -> NER -> SBERT ER/RE -> RDF Turtle bersih):**
   ```powershell
   .\.venv\Scripts\python.exe -m src.extraction.demo_cli --sample 1
   .\.venv\Scripts\python.exe -m src.extraction.demo_cli --sample 2
   .\.venv\Scripts\python.exe -m src.extraction.demo_cli --text "Macan loreng sumatera terancam oleh alih fungsi hutan dan perburuan liar di TN Gunung Leuser."
   ```

## Perintah Tahap 3 (Fuseki TDB2, Penautan LOD `owl:sameAs`, & Federated Query)

4. **Bangun `ontology/lod_links.ttl`, gabung ke `ontology/data_abox.ttl`, dan validasi konsistensi:**
   ```powershell
   python -m src.lod.link_entities
   ```
   Tambahkan `--verify` untuk verifikasi *live* seluruh URI Wikidata & DBpedia (membutuhkan koneksi internet):
   ```powershell
   python -m src.lod.link_entities --verify
   ```

5. **Jalankan server Apache Jena Fuseki persisten (TDB2 + `arq:serviceAllowed`):**
   ```powershell
   .\fuseki\start_fuseki.ps1 -FusekiHome "D:\tools\apache-jena-fuseki"
   ```

6. **Upload T-Box & A-Box serta uji kueri federasi:**
   - **Via Postman:** Import `fuseki/Konservasi_Stage3_LOD.postman_collection.json`, lalu jalankan berurutan dari Folder `1` s.d. `5`.
   - **Via CLI Python (otomatis simpan bukti JSON & CSV ke `outputs/federated_results/`):**
     ```powershell
     python fuseki/run_stage3_queries.py --upload
     python fuseki/run_stage3_queries.py --all
     ```
