"""Upload T-Box & A-Box+LOD ke Apache Jena Fuseki dan jalankan kueri Tahap 3.

Simpan hasil JSON & CSV ke outputs/federated_results/ untuk lampiran Laporan BAB III.

Contoh penggunaan:
    python fuseki/run_stage3_queries.py --upload
    python fuseki/run_stage3_queries.py --query 01_cek_dataset_lokal.rq
    python fuseki/run_stage3_queries.py --all
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TBOX_PATH = PROJECT_ROOT / "ontology" / "ontology_tbox.ttl"
ABOX_PATH = PROJECT_ROOT / "ontology" / "data_abox.ttl"
QUERIES_DIR = PROJECT_ROOT / "fuseki" / "queries"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "federated_results"


def check_ping(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/$/ping", timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


def clear_default_graph(base_url: str, dataset: str) -> None:
    url = f"{base_url.rstrip('/')}/{dataset}/update"
    req = urllib.request.Request(
        url,
        data=b"CLEAR DEFAULT",
        method="POST",
        headers={"Content-Type": "application/sparql-update"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        print(f"[CLEAR] Default graph dikosongkan (HTTP {resp.status}).")


def upload_turtle(base_url: str, dataset: str, ttl_path: Path) -> None:
    url = f"{base_url.rstrip('/')}/{dataset}/data?default"
    payload = ttl_path.read_bytes()
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={"Content-Type": "text/turtle; charset=utf-8"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read().decode("utf-8", errors="replace").strip()
        print(f"[UPLOAD] {ttl_path.name} -> HTTP {resp.status} | {body}")


def run_sparql(base_url: str, dataset: str, query_text: str, timeout: int = 90) -> dict:
    url = f"{base_url.rstrip('/')}/{dataset}/sparql"
    req = urllib.request.Request(
        url,
        data=query_text.encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/sparql-query; charset=utf-8",
            "Accept": "application/sparql-results+json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def save_results(stem: str, data: dict) -> tuple[Path, Path, int]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"{stem}.json"
    csv_path = RESULTS_DIR / f"{stem}.csv"

    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    vars_list = data.get("head", {}).get("vars", [])
    bindings = data.get("results", {}).get("bindings", [])
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=vars_list)
        writer.writeheader()
        for row in bindings:
            writer.writerow({v: row.get(v, {}).get("value", "") for v in vars_list})
    return json_path, csv_path, len(bindings)


def main() -> None:
    parser = argparse.ArgumentParser(description="Helper CLI Upload & Federated SPARQL Tahap 3 (Fuseki)")
    parser.add_argument("--url", default="http://localhost:3030", help="Base URL Apache Jena Fuseki")
    parser.add_argument("--dataset", default="konservasi", help="Nama dataset Fuseki")
    parser.add_argument("--upload", action="store_true", help="Upload ontology_tbox.ttl + data_abox.ttl")
    parser.add_argument("--reset", action="store_true", help="Kosongkan default graph sebelum --upload")
    parser.add_argument("--query", type=str, help="Jalankan satu file .rq di fuseki/queries/")
    parser.add_argument("--all", action="store_true", help="Jalankan seluruh file .rq di fuseki/queries/")
    parser.add_argument("--timeout", type=int, default=90, help="Timeout request HTTP (detik)")
    args = parser.parse_args()

    if not check_ping(args.url):
        print(f"[ERROR] Fuseki tidak merespons di {args.url}/$/ping.")
        print("Jalankan server dulu dengan: .\\fuseki\\start_fuseki.ps1 -FusekiHome \"<path-fuseki>\"")
        sys.exit(1)

    if args.upload:
        if args.reset:
            clear_default_graph(args.url, args.dataset)
        upload_turtle(args.url, args.dataset, TBOX_PATH)
        upload_turtle(args.url, args.dataset, ABOX_PATH)
        cnt_data = run_sparql(args.url, args.dataset, "SELECT (COUNT(*) AS ?total) WHERE { ?s ?p ?o }")
        total = cnt_data["results"]["bindings"][0]["total"]["value"]
        print(f"[INFO] Total triples aktif di /{args.dataset}: {total}")

    targets: list[Path] = []
    if args.query:
        p = QUERIES_DIR / args.query if not Path(args.query).exists() else Path(args.query)
        if not p.exists():
            print(f"[ERROR] File kueri tidak ditemukan: {p}")
            sys.exit(1)
        targets = [p]
    elif args.all:
        targets = sorted(QUERIES_DIR.glob("*.rq"))

    for qpath in targets:
        print(f"\n[QUERY] Menjalankan {qpath.name} ...")
        try:
            res = run_sparql(args.url, args.dataset, qpath.read_text(encoding="utf-8"), timeout=args.timeout)
            jp, cp, nrows = save_results(qpath.stem, res)
            print(f"  OK -> {nrows} baris | JSON: {jp.name} | CSV: {cp.name}")
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:300]
            print(f"  [HTTP {e.code}] {err_body}")
        except Exception as exc:
            print(f"  [GAGAL] {exc}")


if __name__ == "__main__":
    main()
