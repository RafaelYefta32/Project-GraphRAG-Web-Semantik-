"""
Capstone Project Web Semantik (IN264) - Tahap 1
Topik 16: GraphRAG Pengetahuan Konservasi & Taksonomi Satwa Terancam Punah
Target Utama SDGs: Goal 15 (Ekosistem Darat) & Goal 14 (Ekosistem Laut)

Skrip ini menyediakan:
1. `build_tbox()`  : Membangun skema ontologi terpusat (T-Box) sesuai Tahap 1
                     dan Rubrik Nilai (Single Root Taxonomy Tree, rdfs:subClassOf,
                     owl:ObjectProperty & owl:DatatypeProperty lengkap dengan
                     rdfs:domain, rdfs:range, rdfs:subPropertyOf, karakteristik OWL,
                     aksioma disjointness yang konsisten, serta ex:search_terms).
2. `build_abox()`  : Membangun dataset A-Box dari 11 file CSV aktual di direktori
                     kerja (taksonomi, spesies, kawasan lindung, ancaman, instrumen
                     hukum, sumber referensi, penilaian IUCN, estimasi populasi,
                     serta relasi spesies-kawasan, spesies-ancaman, dan spesies-hukum).
3. `validate_kg()` : Memvalidasi konsistensi logika T-Box & A-Box (cek Single Root,
                     siklus hierarki, kovariansi domain/range pada subPropertyOf,
                     kesesuaian domain/range & disjointness A-Box, dan bebas punning).

Penggunaan:
    python build_abox_preview.py [direktori_csv]
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, XSD

# =============================================================================
# Standar Namespace & Enterprise Vocabulary (BAB II.2.1)
# =============================================================================
BASE_URI = "http://example.org/konservasi"
EX = Namespace(f"{BASE_URI}#")
SCHEMA = Namespace("https://schema.org/")
WD = Namespace("http://www.wikidata.org/entity/")
DBR = Namespace("http://dbpedia.org/resource/")


def create_bound_graph() -> Graph:
    """Membuat rdflib.Graph dengan seluruh prefix standar Capstone terikat."""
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


# =============================================================================
# 1. FUNGSI PEMBUATAN T-BOX LENGKAP (ontology_tbox.ttl)
# =============================================================================
def build_tbox() -> Graph:
    """
    Membangun T-Box Ontologi Konservasi & Taksonomi Satwa Terancam Punah
    sesuai Tahap 1 Capstone Project dan Rubrik Penilaian Maksimal:
    - Single Root Taxonomy Tree (berakar pada ex:ConservationDomainEntity)
    - Hierarki kelas lengkap (rdfs:subClassOf) + label @id/@en + definisi
    - Hierarki objek properti & data properti (rdfs:subPropertyOf)
    - Batasan rdfs:domain dan rdfs:range yang konsisten pada seluruh properti
    - Karakteristik OWL valid (TransitiveProperty, FunctionalProperty, inverseOf)
    - Aksioma owl:AllDisjointClasses bebas kontradiksi logika
    - Properti data ex:search_terms untuk Entity Resolution (SBERT) di Tahap 2
    """
    g = create_bound_graph()

    # -------------------------------------------------------------------------
    # Metadata Ontologi (owl:Ontology)
    # -------------------------------------------------------------------------
    ontology_uri = URIRef(BASE_URI)
    g.add((ontology_uri, RDF.type, OWL.Ontology))
    g.add((
        ontology_uri,
        RDFS.label,
        Literal("Ontologi Konservasi dan Taksonomi Satwa Terancam Punah Indonesia", lang="id"),
    ))
    g.add((
        ontology_uri,
        RDFS.label,
        Literal("Indonesian Endangered Wildlife Conservation and Taxonomy Ontology", lang="en"),
    ))
    g.add((
        ontology_uri,
        RDFS.comment,
        Literal(
            "Skema ontologi T-Box terpusat untuk mendukung GraphRAG pengetahuan konservasi, "
            "taksonomi satwa terancam punah, kawasan lindung, ancaman, regulasi, provenans "
            "sumber, serta pemetaan target SDG 14 (Ekosistem Laut) dan SDG 15 (Ekosistem Darat).",
            lang="id",
        ),
    ))
    g.add((
        ontology_uri,
        DCTERMS.title,
        Literal("Ontology T-Box: Konservasi & Taksonomi Satwa Terancam Punah (Topik 16)"),
    ))
    g.add((
        ontology_uri,
        DCTERMS.description,
        Literal(
            "Single-root T-Box ontology covering biological taxonomy, IUCN conservation "
            "assessments, population estimates, threats, protected areas, legal instruments, "
            "evidence provenance, and SDG 14/15 alignment."
        ),
    ))
    g.add((ontology_uri, OWL.versionInfo, Literal("1.0.0")))

    # Helper deklarasi kelas
    def add_class(
        local_name: str,
        parent: Optional[URIRef],
        label_id: str,
        label_en: str,
        comment_id: str,
        see_also: Iterable[URIRef] = (),
    ) -> URIRef:
        cls = EX[local_name]
        g.add((cls, RDF.type, OWL.Class))
        if parent is not None:
            g.add((cls, RDFS.subClassOf, parent))
        g.add((cls, RDFS.label, Literal(label_id, lang="id")))
        g.add((cls, RDFS.label, Literal(label_en, lang="en")))
        g.add((cls, RDFS.comment, Literal(comment_id, lang="id")))
        for ext_uri in see_also:
            g.add((cls, RDFS.seeAlso, ext_uri))
        return cls

    # Helper deklarasi owl:AllDisjointClasses
    def add_all_disjoint(classes: List[URIRef]) -> None:
        if len(classes) < 2:
            return
        disjoint_node = BNode()
        g.add((disjoint_node, RDF.type, OWL.AllDisjointClasses))
        members_list = BNode()
        Collection(g, members_list, classes)
        g.add((disjoint_node, OWL.members, members_list))

    # Helper deklarasi ObjectProperty
    def add_object_property(
        local_name: str,
        domain: URIRef,
        range_cls: URIRef,
        label_id: str,
        label_en: str,
        comment_id: str,
        parent: Optional[URIRef] = None,
        inverse_of: Optional[URIRef] = None,
        transitive: bool = False,
        functional: bool = False,
    ) -> URIRef:
        prop = EX[local_name]
        g.add((prop, RDF.type, OWL.ObjectProperty))
        if transitive:
            g.add((prop, RDF.type, OWL.TransitiveProperty))
        if functional:
            g.add((prop, RDF.type, OWL.FunctionalProperty))
        if parent is not None:
            g.add((prop, RDFS.subPropertyOf, parent))
        g.add((prop, RDFS.domain, domain))
        g.add((prop, RDFS.range, range_cls))
        if inverse_of is not None:
            g.add((prop, OWL.inverseOf, inverse_of))
        g.add((prop, RDFS.label, Literal(label_id, lang="id")))
        g.add((prop, RDFS.label, Literal(label_en, lang="en")))
        g.add((prop, RDFS.comment, Literal(comment_id, lang="id")))
        return prop

    # Helper deklarasi DatatypeProperty
    def add_datatype_property(
        local_name: str,
        domain: URIRef,
        range_dt: URIRef,
        label_id: str,
        label_en: str,
        comment_id: str,
        parent: Optional[URIRef] = None,
        functional: bool = False,
    ) -> URIRef:
        prop = EX[local_name]
        g.add((prop, RDF.type, OWL.DatatypeProperty))
        if functional:
            g.add((prop, RDF.type, OWL.FunctionalProperty))
        if parent is not None:
            g.add((prop, RDFS.subPropertyOf, parent))
        g.add((prop, RDFS.domain, domain))
        g.add((prop, RDFS.range, range_dt))
        g.add((prop, RDFS.label, Literal(label_id, lang="id")))
        g.add((prop, RDFS.label, Literal(label_en, lang="en")))
        g.add((prop, RDFS.comment, Literal(comment_id, lang="id")))
        return prop

    # =========================================================================
    # A. SINGLE ROOT TAXONOMY TREE (rdfs:subClassOf)
    # =========================================================================
    root = add_class(
        "ConservationDomainEntity",
        OWL.Thing,
        "Entitas Domain Konservasi",
        "Conservation Domain Entity",
        "Kelas akar tunggal (Single Root) bagi seluruh entitas dalam ontologi "
        "konservasi dan taksonomi satwa terancam punah.",
        see_also=(SCHEMA.Thing,),
    )

    # -------------------------------------------------------------------------
    # Cabang 1: Taksonomi Biologi (Taxon)
    # -------------------------------------------------------------------------
    taxon = add_class(
        "Taxon",
        root,
        "Takson Biologi",
        "Biological Taxon",
        "Unit klasifikasi biologi pada tingkat kelas, ordo, famili, genus, spesies, maupun subspesies.",
        see_also=(SCHEMA.Taxon, WD.Q16521, DBR.Taxon),
    )
    higher_taxon = add_class(
        "HigherTaxon",
        taxon,
        "Takson Tingkat Tinggi",
        "Higher Taxon",
        "Takson biologi di atas tingkat spesies (Kelas, Ordo, Famili, dan Genus).",
    )
    tax_class = add_class(
        "TaxonomicClass",
        higher_taxon,
        "Kelas Taksonomi",
        "Taxonomic Class",
        "Peringkat taksonomi tingkat kelas (misalnya Mammalia, Aves, Reptilia, Chondrichthyes).",
    )
    tax_order = add_class(
        "TaxonomicOrder",
        higher_taxon,
        "Ordo Taksonomi",
        "Taxonomic Order",
        "Peringkat taksonomi tingkat ordo di bawah kelas (misalnya Carnivora, Primates, Testudines).",
    )
    tax_family = add_class(
        "TaxonomicFamily",
        higher_taxon,
        "Famili Taksonomi",
        "Taxonomic Family",
        "Peringkat taksonomi tingkat famili di bawah ordo (misalnya Felidae, Hominidae, Rhinocerotidae).",
    )
    tax_genus = add_class(
        "TaxonomicGenus",
        higher_taxon,
        "Genus Taksonomi",
        "Taxonomic Genus",
        "Peringkat taksonomi tingkat genus di bawah famili (misalnya Panthera, Pongo, Rhinoceros).",
    )
    species = add_class(
        "Species",
        taxon,
        "Spesies Satwa",
        "Animal Species",
        "Unit dasar klasifikasi biologi pada tingkat spesies.",
    )
    mammal_sp = add_class(
        "MammalSpecies",
        species,
        "Spesies Mamalia",
        "Mammal Species",
        "Spesies satwa yang termasuk dalam kelas Mammalia.",
    )
    bird_sp = add_class(
        "BirdSpecies",
        species,
        "Spesies Burung",
        "Bird Species",
        "Spesies satwa yang termasuk dalam kelas Aves.",
    )
    reptile_sp = add_class(
        "ReptileSpecies",
        species,
        "Spesies Reptil",
        "Reptile Species",
        "Spesies satwa yang termasuk dalam kelas Reptilia.",
    )
    fish_sp = add_class(
        "FishSpecies",
        species,
        "Spesies Ikan",
        "Fish Species",
        "Spesies satwa perairan dari kelas Chondrichthyes atau kelompok ikan lainnya.",
    )
    subspecies = add_class(
        "Subspecies",
        taxon,
        "Subspesies Satwa",
        "Animal Subspecies",
        "Peringkat taksonomi di bawah spesies yang merepresentasikan populasi geografis distingtif.",
    )

    # -------------------------------------------------------------------------
    # Cabang 2: Entitas Geografis & Kawasan Lindung (GeographicEntity)
    # -------------------------------------------------------------------------
    geo_entity = add_class(
        "GeographicEntity",
        root,
        "Entitas Geografis",
        "Geographic Entity",
        "Entitas spasial meliputi wilayah administratif, kawasan konservasi, dan ranah ekosistem.",
        see_also=(SCHEMA.Place,),
    )
    admin_region = add_class(
        "AdministrativeRegion",
        geo_entity,
        "Wilayah Administratif",
        "Administrative Region",
        "Wilayah pembagian administratif pemerintahan.",
    )
    province = add_class(
        "Province",
        admin_region,
        "Provinsi",
        "Province",
        "Wilayah administratif tingkat provinsi di Indonesia.",
    )
    protected_area = add_class(
        "ProtectedArea",
        geo_entity,
        "Kawasan Konservasi / Lindung",
        "Protected Area",
        "Wilayah darat atau perairan yang ditetapkan untuk perlindungan keanekaragaman hayati.",
        see_also=(WD.Q473972, DBR.Protected_area),
    )
    terrestrial_pa = add_class(
        "TerrestrialProtectedArea",
        protected_area,
        "Kawasan Konservasi Darat",
        "Terrestrial Protected Area",
        "Kawasan konservasi yang berfokus pada pengelolaan ekosistem daratan.",
    )
    national_park = add_class(
        "NationalPark",
        terrestrial_pa,
        "Taman Nasional",
        "National Park",
        "Kawasan pelestarian alam dengan ekosistem asli yang dikelola dengan sistem zonasi.",
    )
    marine_pa = add_class(
        "MarineProtectedArea",
        protected_area,
        "Kawasan Konservasi Perairan",
        "Marine Protected Area",
        "Kawasan perairan laut yang dilindungi untuk pelestarian sumber daya ikan dan biota laut.",
    )
    eco_realm = add_class(
        "EcosystemRealm",
        geo_entity,
        "Ranah Ekosistem",
        "Ecosystem Realm",
        "Klasifikasi ranah ekosistem utama tempat hidup satwa (darat/terrestrial atau laut/marine).",
    )

    # -------------------------------------------------------------------------
    # Cabang 3: Ancaman Konservasi (Threat)
    # -------------------------------------------------------------------------
    threat = add_class(
        "Threat",
        root,
        "Ancaman Konservasi",
        "Conservation Threat",
        "Faktor antropogenik, lingkungan, atau biologis yang menekan kelangsungan hidup satwa.",
    )
    direct_exploit = add_class(
        "DirectExploitationThreat",
        threat,
        "Ancaman Eksploitasi Langsung",
        "Direct Exploitation Threat",
        "Ancaman berupa pengambilan, perburuan, penangkapan, atau perdagangan satwa secara langsung.",
    )
    poaching = add_class(
        "Poaching",
        direct_exploit,
        "Perburuan Liar",
        "Poaching",
        "Penangkapan atau pembunuhan satwa liar secara ilegal.",
    )
    illegal_trade = add_class(
        "IllegalWildlifeTrade",
        direct_exploit,
        "Perdagangan Satwa Liar Ilegal",
        "Illegal Wildlife Trade",
        "Perdagangan satwa hidup atau bagian tubuh satwa yang melanggar ketentuan hukum.",
    )
    overfishing = add_class(
        "Overfishing",
        direct_exploit,
        "Penangkapan Berlebih & Interaksi Perikanan",
        "Overfishing and Fisheries Interaction",
        "Eksploitasi perikanan berlebih, tangkapan sampingan (bycatch), dan interaksi perikanan bagan.",
    )
    habitat_env_threat = add_class(
        "HabitatAndEnvironmentalThreat",
        threat,
        "Ancaman Habitat dan Lingkungan",
        "Habitat and Environmental Threat",
        "Ancaman yang merusak, mengurangi, mencemari, atau mengubah kualitas habitat alami satwa.",
    )
    habitat_loss = add_class(
        "HabitatLoss",
        habitat_env_threat,
        "Kehilangan dan Fragmentasi Habitat",
        "Habitat Loss and Fragmentation",
        "Deforestasi, alih fungsi lahan, dan pemecahan habitat alami menjadi petak-petak kecil.",
    )
    infrastructure = add_class(
        "InfrastructureDevelopment",
        habitat_env_threat,
        "Pembangunan Infrastruktur",
        "Infrastructure Development",
        "Pembangunan jalan, bandara, permukiman, atau fasilitas pesisir yang mengganggu habitat.",
    )
    marine_pollution = add_class(
        "MarinePollution",
        habitat_env_threat,
        "Pencemaran Laut dan Sampah Plastik",
        "Marine Pollution and Plastics",
        "Kontaminasi perairan laut oleh sampah plastik, limbah kimia, dan polutan laut lainnya.",
    )
    climate_change = add_class(
        "ClimateChangeImpact",
        habitat_env_threat,
        "Dampak Perubahan Iklim",
        "Climate Change Impact",
        "Pemanasan global, perubahan cuaca ekstrem, dan kenaikan permukaan air laut.",
    )
    bio_threat = add_class(
        "BiologicalThreat",
        threat,
        "Ancaman Biologis & Intrinsik",
        "Biological and Intrinsic Threat",
        "Ancaman yang bersumber dari penyakit atau kerentanan demografis/genetik populasi.",
    )
    disease = add_class(
        "Disease",
        bio_threat,
        "Penyakit Satwa",
        "Wildlife Disease",
        "Wabah atau patogen infeksius yang mengancam kesehatan dan kelangsungan populasi satwa.",
    )
    small_pop = add_class(
        "SmallPopulationEffect",
        bio_threat,
        "Efek Populasi Kecil & Inbreeding",
        "Small Population Effect",
        "Kerentanan akibat ukuran populasi sangat kecil, perkawinan sedarah, dan sebaran sempit.",
    )

    # -------------------------------------------------------------------------
    # Cabang 4: Instrumen Hukum & Regulasi (LegalInstrument)
    # -------------------------------------------------------------------------
    legal_inst = add_class(
        "LegalInstrument",
        root,
        "Instrumen Hukum Konservasi",
        "Conservation Legal Instrument",
        "Peraturan perundang-undangan nasional maupun konvensi internasional terkait perlindungan satwa.",
        see_also=(SCHEMA.Legislation,),
    )
    national_legal = add_class(
        "NationalLegalInstrument",
        legal_inst,
        "Instrumen Hukum Nasional",
        "National Legal Instrument",
        "Peraturan perundang-undangan yang berlaku pada yurisdiksi nasional Republik Indonesia.",
    )
    national_law = add_class(
        "NationalLaw",
        national_legal,
        "Undang-Undang",
        "National Law",
        "Undang-Undang tingkat nasional terkait konservasi sumber daya alam hayati dan ekosistemnya.",
    )
    gov_reg = add_class(
        "GovernmentRegulation",
        national_legal,
        "Peraturan Pemerintah",
        "Government Regulation",
        "Peraturan Pemerintah sebagai aturan pelaksana Undang-Undang di bidang pengawetan jenis.",
    )
    min_reg = add_class(
        "MinisterialRegulation",
        national_legal,
        "Peraturan / Keputusan Menteri",
        "Ministerial Regulation",
        "Peraturan Menteri atau Keputusan Menteri (mis. Permen LHK, Kepmen KP) penetapan jenis dilindungi.",
    )
    intl_conv = add_class(
        "InternationalConvention",
        legal_inst,
        "Konvensi Internasional",
        "International Convention",
        "Perjanjian atau konvensi multilateral lintas negara terkait konservasi dan perdagangan satwa.",
    )

    # -------------------------------------------------------------------------
    # Cabang 5: Status Konservasi & Daftar Perlindungan (ConservationStatus)
    # -------------------------------------------------------------------------
    cons_status = add_class(
        "ConservationStatus",
        root,
        "Status Konservasi",
        "Conservation Status",
        "Kategori risiko kepunahan atau tingkat pengendalian perdagangan internasional suatu takson.",
    )
    iucn_cat = add_class(
        "IUCNRedListCategory",
        cons_status,
        "Kategori Daftar Merah IUCN",
        "IUCN Red List Category",
        "Kategori status kepunahan resmi berdasarkan kriteria IUCN Red List of Threatened Species.",
        see_also=(WD.Q11394, DBR.IUCN_Red_List),
    )
    threatened_cat = add_class(
        "ThreatenedCategory",
        iucn_cat,
        "Kategori Terancam Punah IUCN",
        "IUCN Threatened Category",
        "Kategori IUCN yang tergolong terancam punah: Critically Endangered (CR), Endangered (EN), dan Vulnerable (VU).",
    )
    non_threatened_cat = add_class(
        "NonThreatenedCategory",
        iucn_cat,
        "Kategori Tidak Terancam IUCN",
        "IUCN Non-Threatened Category",
        "Kategori IUCN berisiko lebih rendah: Near Threatened (NT) dan Least Concern (LC).",
    )
    cites_appendix = add_class(
        "CITESAppendix",
        cons_status,
        "Apendiks CITES",
        "CITES Appendix",
        "Daftar tingkat pengendalian perdagangan internasional satwa di bawah konvensi CITES (Appendix I, II, III).",
    )

    # -------------------------------------------------------------------------
    # Cabang 6: Rekaman Bukti, Penilaian & Observasi (EvidenceRecord)
    # -------------------------------------------------------------------------
    evidence_rec = add_class(
        "EvidenceRecord",
        root,
        "Rekaman Bukti Konservasi",
        "Conservation Evidence Record",
        "Rekaman fakta berprovenans yang memuat atribut waktu, sumber rujukan, catatan, dan status verifikasi.",
    )
    cons_assess = add_class(
        "ConservationAssessment",
        evidence_rec,
        "Penilaian Status Konservasi",
        "Conservation Assessment",
        "Rekaman evaluasi historis maupun terkini mengenai status konservasi suatu takson.",
    )
    iucn_assess = add_class(
        "IUCNAssessment",
        cons_assess,
        "Penilaian Daftar Merah IUCN",
        "IUCN Red List Assessment",
        "Rekaman penilaian status risiko kepunahan takson oleh IUCN pada tahun tertentu.",
    )
    pop_est = add_class(
        "PopulationEstimate",
        evidence_rec,
        "Estimasi Populasi",
        "Population Estimate",
        "Rekaman estimasi jumlah individu (batas minimum dan maksimum) suatu takson pada tahun dan cakupan tertentu.",
    )
    occ_rec = add_class(
        "OccurrenceRecord",
        evidence_rec,
        "Rekaman Keberadaan Satwa",
        "Species Occurrence Record",
        "Rekaman bukti keberadaan atau sebaran suatu takson pada kawasan konservasi tertentu.",
    )
    threat_rec = add_class(
        "ThreatRecord",
        evidence_rec,
        "Rekaman Ancaman Satwa",
        "Species Threat Record",
        "Rekaman bukti spesifik mengenai ancaman yang dihadapi oleh suatu takson beserta sumber rujukannya.",
    )
    legal_rec = add_class(
        "LegalProtectionRecord",
        evidence_rec,
        "Rekaman Status Perlindungan Hukum",
        "Legal Protection Record",
        "Rekaman bukti perlindungan regulasi nasional maupun pencantuman CITES pada suatu takson.",
    )

    # -------------------------------------------------------------------------
    # Cabang 7: Sumber Informasi & Referensi (InformationSource)
    # -------------------------------------------------------------------------
    info_source = add_class(
        "InformationSource",
        root,
        "Sumber Informasi",
        "Information Source",
        "Dokumen rujukan primer maupun sekunder yang mendasari fakta dalam basis pengetahuan.",
        see_also=(SCHEMA.CreativeWork,),
    )
    sci_pub = add_class(
        "ScientificPublication",
        info_source,
        "Publikasi Ilmiah",
        "Scientific Publication",
        "Artikel jurnal ilmiah peer-reviewed atau karya tulis pada repositori akademik.",
    )
    official_rep = add_class(
        "OfficialReport",
        info_source,
        "Laporan Resmi & Fact Sheet",
        "Official Report and Factsheet",
        "Laporan resmi lembaga konservasi (mis. IUCN World Heritage Outlook, BirdLife, ISRA factsheet).",
    )
    reg_doc = add_class(
        "RegulatoryDocument",
        info_source,
        "Dokumen Regulasi",
        "Regulatory Document",
        "Naskah resmi peraturan perundang-undangan atau metadata JDIH/BPK.",
    )
    news_art = add_class(
        "NewsArticle",
        info_source,
        "Artikel Berita & Media",
        "News Article and Media",
        "Berita media massa, rilis pers, artikel populer, maupun infografis konservasi.",
    )
    org_web = add_class(
        "OrganizationWebpage",
        info_source,
        "Halaman Organisasi & Referensi Sekunder",
        "Organization Webpage and Secondary Reference",
        "Laman resmi organisasi konservasi atau ensiklopedia rujukan sekunder.",
    )

    # -------------------------------------------------------------------------
    # Cabang 8: Organisasi (Organization)
    # -------------------------------------------------------------------------
    org = add_class(
        "Organization",
        root,
        "Organisasi",
        "Organization",
        "Lembaga, badan penilai internasional, atau institusi terkait konservasi.",
        see_also=(SCHEMA.Organization,),
    )
    cons_org = add_class(
        "ConservationOrganization",
        org,
        "Organisasi Konservasi",
        "Conservation Organization",
        "Organisasi yang melakukan penilaian status konservasi atau pengelolaan satwa (mis. IUCN).",
    )

    # -------------------------------------------------------------------------
    # Cabang 9: Target SDGs (SDGGoal)
    # -------------------------------------------------------------------------
    sdg_goal = add_class(
        "SDGGoal",
        root,
        "Tujuan Pembangunan Berkelanjutan (SDGs)",
        "Sustainable Development Goal",
        "Target Sustainable Development Goals PBB yang relevan (khususnya SDG 14 dan SDG 15).",
    )

    # -------------------------------------------------------------------------
    # Aksioma Disjointness (owl:AllDisjointClasses) — Terverifikasi Konsisten
    # -------------------------------------------------------------------------
    add_all_disjoint([
        taxon, geo_entity, threat, legal_inst, cons_status,
        evidence_rec, info_source, org, sdg_goal,
    ])
    add_all_disjoint([higher_taxon, species, subspecies])
    add_all_disjoint([tax_class, tax_order, tax_family, tax_genus])
    add_all_disjoint([mammal_sp, bird_sp, reptile_sp, fish_sp])
    add_all_disjoint([admin_region, protected_area, eco_realm])
    add_all_disjoint([terrestrial_pa, marine_pa])
    add_all_disjoint([direct_exploit, habitat_env_threat, bio_threat])
    add_all_disjoint([poaching, illegal_trade, overfishing])
    add_all_disjoint([habitat_loss, infrastructure, marine_pollution, climate_change])
    add_all_disjoint([disease, small_pop])
    add_all_disjoint([national_legal, intl_conv])
    add_all_disjoint([national_law, gov_reg, min_reg])
    add_all_disjoint([iucn_cat, cites_appendix])
    add_all_disjoint([threatened_cat, non_threatened_cat])
    add_all_disjoint([cons_assess, pop_est, occ_rec, threat_rec, legal_rec])
    add_all_disjoint([sci_pub, official_rep, reg_doc, news_art, org_web])

    # =========================================================================
    # B. OBJEK PROPERTI & HIERARKI PROPERTI (owl:ObjectProperty, rdfs:subPropertyOf)
    # =========================================================================

    # 1. Relasi Taksonomi
    p_tax_rel = add_object_property(
        "hasTaxonomicRelation",
        taxon,
        taxon,
        "memiliki relasi taksonomi dengan",
        "has taxonomic relation",
        "Super-properti bagi seluruh relasi hierarki antar-takson biologi.",
    )
    p_parent_taxon = add_object_property(
        "hasParentTaxon",
        taxon,
        taxon,
        "memiliki takson induk (transitif)",
        "has parent taxon",
        "Menghubungkan suatu takson ke seluruh takson leluhurnya secara transitif "
        "(Subspecies -> Species -> Genus -> Family -> Order -> Class).",
        parent=p_tax_rel,
        transitive=True,
    )
    add_object_property(
        "hasDirectParentTaxon",
        taxon,
        taxon,
        "memiliki takson induk langsung",
        "has direct parent taxon",
        "Menghubungkan suatu takson tepat satu tingkat di atasnya dalam klasifikasi biologi. "
        "Bersifat fungsional dan menjadi sub-properti dari ex:hasParentTaxon.",
        parent=p_parent_taxon,
        functional=True,
    )
    add_object_property(
        "hasChildTaxon",
        taxon,
        taxon,
        "memiliki takson anak",
        "has child taxon",
        "Relasi kebalikan dari ex:hasParentTaxon yang menunjuk ke takson di bawahnya.",
        parent=p_tax_rel,
        inverse_of=p_parent_taxon,
    )

    # 2. Relasi Geografis & Sebaran Kawasan
    p_assoc_loc = add_object_property(
        "associatedWithLocation",
        root,
        geo_entity,
        "berasosiasi dengan lokasi",
        "associated with location",
        "Super-properti bagi seluruh relasi spasial menuju entitas geografis atau ekosistem.",
    )
    p_occurs_in = add_object_property(
        "occursIn",
        taxon,
        protected_area,
        "ditemukan di kawasan",
        "occurs in protected area",
        "Menyatakan bahwa suatu takson ditemukan atau memiliki sebaran di kawasan lindung tertentu.",
        parent=p_assoc_loc,
    )
    add_object_property(
        "soleWildPopulationIn",
        taxon,
        protected_area,
        "satu-satunya populasi liar berada di",
        "sole wild population in",
        "Sub-properti khusus dari ex:occursIn bagi takson yang seluruh populasi liarnya hanya tersisa "
        "di satu kawasan konservasi (mis. Badak Jawa di TN Ujung Kulon).",
        parent=p_occurs_in,
    )
    add_object_property(
        "hostsTaxon",
        protected_area,
        taxon,
        "menjadi habitat bagi takson",
        "hosts taxon",
        "Relasi kebalikan dari ex:occursIn dari kawasan konservasi menuju takson satwa.",
        inverse_of=p_occurs_in,
    )
    p_located_in = add_object_property(
        "locatedIn",
        geo_entity,
        geo_entity,
        "berlokasi di",
        "located in",
        "Relasi transitif ketercakupan spasial antar-entitas geografis.",
        parent=p_assoc_loc,
        transitive=True,
    )
    add_object_property(
        "locatedInProvince",
        protected_area,
        province,
        "berlokasi di provinsi",
        "located in province",
        "Menunjukkan provinsi tempat suatu kawasan konservasi berada.",
        parent=p_located_in,
    )
    add_object_property(
        "inhabitsRealm",
        taxon,
        eco_realm,
        "mendiami ranah ekosistem",
        "inhabits ecosystem realm",
        "Menghubungkan takson satwa ke ranah ekosistem utamanya (darat atau laut).",
        parent=p_assoc_loc,
    )

    # 3. Relasi Ancaman
    p_affected_by = add_object_property(
        "affectedBy",
        taxon,
        threat,
        "terdampak oleh",
        "affected by",
        "Super-properti bagi faktor tekanan atau ancaman yang mempengaruhi suatu takson.",
    )
    p_threatened_by = add_object_property(
        "threatenedBy",
        taxon,
        threat,
        "terancam oleh",
        "threatened by",
        "Menghubungkan takson satwa dengan ancaman konservasi yang menurunkan populasinya.",
        parent=p_affected_by,
    )
    add_object_property(
        "criticallyThreatenedBy",
        taxon,
        threat,
        "terancam kritis oleh",
        "critically threatened by",
        "Sub-properti khusus dari ex:threatenedBy untuk inferensi ancaman pada takson berstatus Kritis (CR).",
        parent=p_threatened_by,
    )
    add_object_property(
        "threatens",
        threat,
        taxon,
        "mengancam takson",
        "threatens taxon",
        "Relasi kebalikan dari ex:threatenedBy dari ancaman menuju takson yang terdampak.",
        inverse_of=p_threatened_by,
    )

    # 4. Relasi Hukum & Regulasi
    p_regulated_by = add_object_property(
        "regulatedBy",
        taxon,
        legal_inst,
        "diatur oleh instrumen hukum",
        "regulated by legal instrument",
        "Super-properti bagi keterikatan suatu takson pada instrumen hukum konservasi.",
    )
    p_protected_by = add_object_property(
        "protectedBy",
        taxon,
        legal_inst,
        "dilindungi oleh",
        "protected by",
        "Menunjukkan instrumen hukum yang memberikan status perlindungan bagi suatu takson.",
        parent=p_regulated_by,
    )
    add_object_property(
        "protectedByNationalRegulation",
        taxon,
        national_legal,
        "dilindungi oleh regulasi nasional",
        "protected by national regulation",
        "Sub-properti khusus dari ex:protectedBy untuk perlindungan di bawah hukum nasional Indonesia.",
        parent=p_protected_by,
    )
    add_object_property(
        "protectsTaxon",
        legal_inst,
        taxon,
        "melindungi takson",
        "protects taxon",
        "Relasi kebalikan dari ex:protectedBy dari instrumen hukum menuju takson yang dilindungi.",
        inverse_of=p_protected_by,
    )
    p_amended_by = add_object_property(
        "amendedBy",
        legal_inst,
        legal_inst,
        "diubah oleh (transitif)",
        "amended by",
        "Relasi transitif yang menghubungkan regulasi lama ke regulasi perubahan/penggantinya.",
        transitive=True,
    )
    add_object_property(
        "directlyAmendedBy",
        legal_inst,
        legal_inst,
        "diubah langsung oleh",
        "directly amended by",
        "Sub-properti langsung dari ex:amendedBy sesuai riwayat perubahan regulasi eksplisit.",
        parent=p_amended_by,
    )
    add_object_property(
        "amends",
        legal_inst,
        legal_inst,
        "mengubah regulasi",
        "amends legal instrument",
        "Relasi kebalikan dari ex:amendedBy yang menunjuk regulasi terdahulu yang diubah.",
        inverse_of=p_amended_by,
    )
    add_object_property(
        "partOfConvention",
        cites_appendix,
        intl_conv,
        "bagian dari konvensi",
        "part of convention",
        "Menghubungkan Apendiks CITES (Appendix I/II/III) ke instrumen induk konvensi CITES.",
    )

    # 5. Relasi Status Konservasi & Pemetaan SDGs
    p_cons_status = add_object_property(
        "hasConservationStatus",
        taxon,
        cons_status,
        "memiliki status konservasi",
        "has conservation status",
        "Super-properti yang mengaitkan takson dengan status IUCN maupun daftar Apendiks CITES.",
    )
    add_object_property(
        "hasCurrentIUCNStatus",
        taxon,
        iucn_cat,
        "memiliki status IUCN terkini",
        "has current IUCN status",
        "Menyatakan kategori Daftar Merah IUCN terbaru untuk suatu takson (fungsional).",
        parent=p_cons_status,
        functional=True,
    )
    add_object_property(
        "listedInCITES",
        taxon,
        cites_appendix,
        "terdaftar dalam Apendiks CITES",
        "listed in CITES appendix",
        "Menyatakan pencantuman suatu takson pada Apendiks CITES tertentu.",
        parent=p_cons_status,
    )
    p_aligned_sdg = add_object_property(
        "alignedWithSDG",
        root,
        sdg_goal,
        "selaras dengan target SDG",
        "aligned with SDG",
        "Super-properti yang mengaitkan entitas konservasi dengan target SDG (SDG 14 atau SDG 15).",
    )
    add_object_property(
        "taxonAlignedWithSDG",
        taxon,
        sdg_goal,
        "takson selaras dengan target SDG",
        "taxon aligned with SDG",
        "Menghubungkan takson satwa dengan target utama SDG yang dilayani konservasinya.",
        parent=p_aligned_sdg,
    )
    add_object_property(
        "realmAlignedWithSDG",
        eco_realm,
        sdg_goal,
        "ranah ekosistem selaras dengan SDG",
        "ecosystem realm aligned with SDG",
        "Menghubungkan ranah ekosistem darat ke SDG 15 dan ranah laut ke SDG 14.",
        parent=p_aligned_sdg,
    )

    # 6. Relasi Rekaman Bukti, Penilaian, Estimasi Populasi & Provenans
    p_has_evidence = add_object_property(
        "hasEvidenceRecord",
        taxon,
        evidence_rec,
        "memiliki rekaman bukti",
        "has evidence record",
        "Super-properti yang menghubungkan takson ke rekaman penilaian, estimasi, keberadaan, ancaman, atau hukum.",
    )
    p_has_assess = add_object_property(
        "hasAssessment",
        taxon,
        cons_assess,
        "memiliki riwayat penilaian status",
        "has conservation assessment",
        "Menghubungkan takson ke rekaman penilaian status konservasi (historis maupun terkini).",
        parent=p_has_evidence,
    )
    p_has_pop = add_object_property(
        "hasPopulationEstimate",
        taxon,
        pop_est,
        "memiliki estimasi populasi",
        "has population estimate",
        "Menghubungkan takson ke rekaman estimasi populasi (termasuk perbedaan antar sumber).",
        parent=p_has_evidence,
    )
    add_object_property(
        "hasOccurrenceRecord",
        taxon,
        occ_rec,
        "memiliki rekaman keberadaan",
        "has occurrence record",
        "Menghubungkan takson ke rekaman bukti keberadaan di kawasan konservasi.",
        parent=p_has_evidence,
    )
    add_object_property(
        "hasThreatRecord",
        taxon,
        threat_rec,
        "memiliki rekaman ancaman",
        "has threat record",
        "Menghubungkan takson ke rekaman bukti ancaman konservasi berprovenans.",
        parent=p_has_evidence,
    )
    add_object_property(
        "hasLegalProtectionRecord",
        taxon,
        legal_rec,
        "memiliki rekaman perlindungan hukum",
        "has legal protection record",
        "Menghubungkan takson ke rekaman bukti status hukum atau CITES berprovenans.",
        parent=p_has_evidence,
    )
    p_about_taxon = add_object_property(
        "aboutTaxon",
        evidence_rec,
        taxon,
        "merujuk pada takson",
        "about taxon",
        "Relasi kebalikan dari ex:hasEvidenceRecord dari rekaman bukti menuju takson terkait.",
        inverse_of=p_has_evidence,
    )
    add_object_property(
        "assessesTaxon",
        cons_assess,
        taxon,
        "menilai takson",
        "assesses taxon",
        "Relasi dari rekaman penilaian status konservasi menuju takson yang dinilai.",
        parent=p_about_taxon,
        inverse_of=p_has_assess,
    )
    add_object_property(
        "estimatesTaxon",
        pop_est,
        taxon,
        "mengestimasi populasi takson",
        "estimates taxon",
        "Relasi dari rekaman estimasi populasi menuju takson yang diestimasi.",
        parent=p_about_taxon,
        inverse_of=p_has_pop,
    )
    add_object_property(
        "assignsStatus",
        cons_assess,
        iucn_cat,
        "menetapkan status IUCN",
        "assigns IUCN status",
        "Menghubungkan rekaman penilaian konservasi ke kategori Daftar Merah IUCN yang ditetapkan.",
    )
    add_object_property(
        "assessedBy",
        cons_assess,
        org,
        "dinilai oleh organisasi",
        "assessed by organization",
        "Menunjukkan lembaga penilai (mis. IUCN) yang menerbitkan penilaian status.",
    )
    add_object_property(
        "recordsProtectedArea",
        occ_rec,
        protected_area,
        "mencatat kawasan lindung",
        "records protected area",
        "Menghubungkan rekaman keberadaan satwa ke kawasan konservasi terkait.",
    )
    add_object_property(
        "recordsThreat",
        threat_rec,
        threat,
        "mencatat ancaman",
        "records threat",
        "Menghubungkan rekaman ancaman berprovenans ke entitas ancaman terkait.",
    )
    add_object_property(
        "recordsLegalInstrument",
        legal_rec,
        legal_inst,
        "mencatat instrumen hukum",
        "records legal instrument",
        "Menghubungkan rekaman perlindungan hukum ke regulasi nasional terkait.",
    )
    add_object_property(
        "recordsCITESAppendix",
        legal_rec,
        cites_appendix,
        "mencatat Apendiks CITES",
        "records CITES appendix",
        "Menghubungkan rekaman perlindungan hukum ke Apendiks CITES terkait.",
    )
    add_object_property(
        "supportedBySource",
        root,
        info_source,
        "didukung oleh sumber referensi",
        "supported by information source",
        "Menyediakan tautan provenans dari entitas atau rekaman bukti menuju dokumen sumber rujukan.",
    )

    # =========================================================================
    # C. PROPERTI DATA & HIERARKI DATA PROPERTI (owl:DatatypeProperty)
    #    Termasuk ex:search_terms (Wajib Rubrik Tahap 1 & Tahap 2 SBERT)
    # =========================================================================

    # Properti wajib Rubrik: ex:search_terms
    add_datatype_property(
        "search_terms",
        root,
        XSD.string,
        "istilah pencarian / sinonim",
        "search terms / synonyms",
        "Daftar sinonim, variasi ejaan, nama daerah, maupun istilah bahasa Inggris untuk "
        "pencocokan semantik dan Entity Resolution berbasis Sentence-BERT (SBERT).",
    )

    # Hierarki properti nama (ex:hasName)
    p_has_name = add_datatype_property(
        "hasName",
        root,
        XSD.string,
        "memiliki nama",
        "has name",
        "Super-properti data bagi seluruh representasi nama atau judul entitas.",
    )
    add_datatype_property(
        "scientificName",
        taxon,
        XSD.string,
        "nama ilmiah",
        "scientific name",
        "Nama ilmiah binomial/trinomial atau nama takson resmi sesuai tata nama biologi.",
        parent=p_has_name,
    )
    add_datatype_property(
        "commonNameId",
        taxon,
        XSD.string,
        "nama umum (Bahasa Indonesia)",
        "Indonesian common name",
        "Nama lokal atau nama umum satwa dalam Bahasa Indonesia.",
        parent=p_has_name,
    )
    add_datatype_property(
        "areaNameId",
        protected_area,
        XSD.string,
        "nama kawasan (Bahasa Indonesia)",
        "Indonesian protected area name",
        "Nama resmi kawasan konservasi dalam Bahasa Indonesia.",
        parent=p_has_name,
    )
    add_datatype_property(
        "instrumentTitle",
        legal_inst,
        XSD.string,
        "judul instrumen hukum",
        "legal instrument title",
        "Judul resmi peraturan perundang-undangan atau konvensi internasional.",
        parent=p_has_name,
    )
    add_datatype_property(
        "sourceTitle",
        info_source,
        XSD.string,
        "judul sumber referensi (Bahasa Indonesia)",
        "information source title",
        "Judul dokumen, artikel, laporan, atau peraturan dalam Bahasa Indonesia.",
        parent=p_has_name,
    )
    add_datatype_property(
        "sourceOriginalTitle",
        info_source,
        XSD.string,
        "judul asli sumber referensi",
        "original source title",
        "Judul asli dokumen sumber sesuai bahasa publikasi aslinya untuk keperluan verifikasi sitasi.",
        parent=p_has_name,
    )

    # Hierarki properti tahun (ex:hasYear)
    p_has_year = add_datatype_property(
        "hasYear",
        root,
        XSD.integer,
        "memiliki tahun",
        "has year",
        "Super-properti temporal bertipe xsd:integer untuk memudahkan perbandingan rentang tahun pada SPARQL/SWRL.",
    )
    add_datatype_property(
        "assessmentYear",
        cons_assess,
        XSD.integer,
        "tahun penilaian",
        "assessment year",
        "Tahun pelaksanaan atau publikasi penilaian status IUCN.",
        parent=p_has_year,
    )
    add_datatype_property(
        "estimateYear",
        pop_est,
        XSD.integer,
        "tahun estimasi populasi",
        "population estimate year",
        "Tahun pencatatan atau publikasi estimasi populasi satwa.",
        parent=p_has_year,
    )
    add_datatype_property(
        "enactmentYear",
        legal_inst,
        XSD.integer,
        "tahun penetapan regulasi",
        "enactment year",
        "Tahun penetapan atau pengesahan instrumen hukum konservasi.",
        parent=p_has_year,
    )
    add_datatype_property(
        "publicationYear",
        info_source,
        XSD.integer,
        "tahun terbit sumber",
        "publication year",
        "Tahun terbit dokumen sumber informasi.",
        parent=p_has_year,
    )

    # Properti kuantitatif & taksonomi
    add_datatype_property(
        "taxonomicRank",
        taxon,
        XSD.string,
        "peringkat taksonomi",
        "taxonomic rank",
        "Tingkatan takson biologi (Class, Order, Family, Genus, Species, atau Subspecies).",
    )
    add_datatype_property(
        "populationMin",
        pop_est,
        XSD.integer,
        "estimasi populasi minimum",
        "minimum population estimate",
        "Batas bawah jumlah individu satwa pada rekaman estimasi populasi.",
    )
    add_datatype_property(
        "populationMax",
        pop_est,
        XSD.integer,
        "estimasi populasi maksimum",
        "maximum population estimate",
        "Batas atas jumlah individu satwa pada rekaman estimasi populasi.",
    )
    add_datatype_property(
        "populationScope",
        pop_est,
        XSD.string,
        "cakupan estimasi populasi",
        "population estimate scope",
        "Ruang lingkup spasial atau demografis estimasi (mis. seluruh populasi liar, individu dewasa, atau kawasan tertentu).",
    )

    # Properti kode status & SDG
    add_datatype_property(
        "iucnCode",
        iucn_cat,
        XSD.string,
        "kode IUCN",
        "IUCN category code",
        "Kode standar kategori Daftar Merah IUCN (CR, EN, VU, NT, LC).",
        functional=True,
    )
    add_datatype_property(
        "citesAppendixCode",
        cites_appendix,
        XSD.string,
        "kode Apendiks CITES",
        "CITES appendix code",
        "Kode Apendiks CITES (Appendix I, Appendix II, Appendix III).",
        functional=True,
    )
    add_datatype_property(
        "sdgNumber",
        sdg_goal,
        XSD.integer,
        "nomor tujuan SDG",
        "SDG goal number",
        "Nomor tujuan Sustainable Development Goals (mis. 14 atau 15).",
        functional=True,
    )

    # Properti provenans, verifikasi & metadata sumber
    add_datatype_property(
        "publisherName",
        info_source,
        XSD.string,
        "nama penerbit",
        "publisher name",
        "Nama lembaga, media, atau jurnal yang menerbitkan sumber informasi.",
    )
    add_datatype_property(
        "sourceUrl",
        info_source,
        XSD.anyURI,
        "tautan URL sumber",
        "source URL",
        "Alamat URL resmi menuju dokumen atau halaman sumber referensi.",
    )
    add_datatype_property(
        "sourceType",
        info_source,
        XSD.string,
        "jenis sumber",
        "source type",
        "Kategori dokumen sumber (mis. Jurnal, Regulasi, Laporan IUCN, Berita, Lembar fakta).",
    )
    add_datatype_property(
        "verificationStatus",
        root,
        XSD.string,
        "status verifikasi",
        "verification status",
        "Kode status verifikasi data: 'V' (terverifikasi langsung dari sumber terkumpul) "
        "atau 'K' (berasal dari pengetahuan domain/perlu verifikasi sumber primer tambahan).",
    )
    add_datatype_property(
        "notes",
        root,
        XSD.string,
        "catatan analisis",
        "analytical notes",
        "Catatan kontekstual, penanda konflik antar sumber, atau keterangan tambahan fakta.",
    )
    add_datatype_property(
        "recordedRelationType",
        evidence_rec,
        XSD.string,
        "jenis relasi tercatat",
        "recorded relation type",
        "Nama relasi spesifik yang direkam oleh bukti (mis. occursIn, soleWildPopulationIn, protectedBy, listedInCITES).",
    )

    return g


# =============================================================================
# 2. HELPER KONVERSI CSV -> A-BOX
# =============================================================================
def _read_csv_rows(data_dir: Path, filename: str) -> List[Dict[str, str]]:
    path = data_dir / filename
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [
            {k.strip(): (v.strip() if v is not None else "") for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def _split_values(raw: str, sep: str = "|") -> List[str]:
    return [item.strip() for item in raw.split(sep) if item.strip()]


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text.strip())
    return cleaned.strip("_")


def _add_search_terms(g: Graph, subject: URIRef, terms: Iterable[str]) -> None:
    seen: Set[str] = set()
    for term in terms:
        t = term.strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            g.add((subject, EX.search_terms, Literal(t)))


def _add_source_links(g: Graph, subject: URIRef, raw_source_ids: str) -> None:
    for sid in _split_values(raw_source_ids, sep=","):
        g.add((subject, EX.supportedBySource, EX[sid]))


# =============================================================================
# 3. FUNGSI PEMBUATAN A-BOX SESUAI 11 FILE CSV (data_abox.ttl)
# =============================================================================
def build_abox(data_dir: str | Path = ".") -> Graph:
    """
    Membangun A-Box RDF/Turtle lengkap dari seluruh 11 file CSV aktual:
      1. taxonomy_higher.csv
      2. species.csv
      3. protected_areas.csv
      4. threats.csv
      5. legal_instruments.csv
      6. sources.csv
      7. assessments.csv
      8. population_estimates.csv
      9. species_area.csv
     10. species_threat.csv
     11. species_legal.csv
    """
    base = Path(data_dir)
    g = create_bound_graph()

    # -------------------------------------------------------------------------
    # A. Individu Referensi Terkontrol (IUCN, CITES, Realm, SDG)
    # -------------------------------------------------------------------------
    iucn_definitions = [
        ("IUCN_CR", "ThreatenedCategory", "CR", "Kritis (Critically Endangered)", "Critically Endangered",
         ["cr", "critically endangered", "kritis", "sangat terancam punah"]),
        ("IUCN_EN", "ThreatenedCategory", "EN", "Genting / Terancam Punah (Endangered)", "Endangered",
         ["en", "endangered", "genting", "terancam punah"]),
        ("IUCN_VU", "ThreatenedCategory", "VU", "Rentan (Vulnerable)", "Vulnerable",
         ["vu", "vulnerable", "rentan"]),
        ("IUCN_NT", "NonThreatenedCategory", "NT", "Hampir Terancam (Near Threatened)", "Near Threatened",
         ["nt", "near threatened", "hampir terancam"]),
        ("IUCN_LC", "NonThreatenedCategory", "LC", "Risiko Rendah (Least Concern)", "Least Concern",
         ["lc", "least concern", "risiko rendah"]),
    ]
    for uri_id, cls_name, code, lbl_id, lbl_en, synonyms in iucn_definitions:
        u = EX[uri_id]
        g.add((u, RDF.type, EX[cls_name]))
        g.add((u, RDF.type, OWL.NamedIndividual))
        g.add((u, RDFS.label, Literal(lbl_id, lang="id")))
        g.add((u, RDFS.label, Literal(lbl_en, lang="en")))
        g.add((u, EX.iucnCode, Literal(code)))
        _add_search_terms(g, u, synonyms)

    cites_definitions = [
        ("CITES_Appendix_I", "Appendix I", "Apendiks I CITES", "CITES Appendix I",
         ["appendix i", "apendiks i", "cites appendix i", "cites i"]),
        ("CITES_Appendix_II", "Appendix II", "Apendiks II CITES", "CITES Appendix II",
         ["appendix ii", "apendiks ii", "cites appendix ii", "cites ii"]),
        ("CITES_Appendix_III", "Appendix III", "Apendiks III CITES", "CITES Appendix III",
         ["appendix iii", "apendiks iii", "cites appendix iii", "cites iii"]),
    ]
    cites_lookup: Dict[str, URIRef] = {}
    for uri_id, code, lbl_id, lbl_en, synonyms in cites_definitions:
        u = EX[uri_id]
        cites_lookup[code] = u
        g.add((u, RDF.type, EX.CITESAppendix))
        g.add((u, RDF.type, OWL.NamedIndividual))
        g.add((u, RDFS.label, Literal(lbl_id, lang="id")))
        g.add((u, RDFS.label, Literal(lbl_en, lang="en")))
        g.add((u, EX.citesAppendixCode, Literal(code)))
        g.add((u, EX.partOfConvention, EX.CITES))
        _add_search_terms(g, u, synonyms)

    sdg_definitions = [
        ("SDG14", 14, "SDG 14: Ekosistem Laut", "SDG 14: Life Below Water",
         ["sdg 14", "sdg14", "goal 14", "ekosistem laut", "life below water"]),
        ("SDG15", 15, "SDG 15: Ekosistem Darat", "SDG 15: Life on Land",
         ["sdg 15", "sdg15", "goal 15", "ekosistem darat", "life on land"]),
    ]
    for uri_id, num, lbl_id, lbl_en, synonyms in sdg_definitions:
        u = EX[uri_id]
        g.add((u, RDF.type, EX.SDGGoal))
        g.add((u, RDF.type, OWL.NamedIndividual))
        g.add((u, RDFS.label, Literal(lbl_id, lang="id")))
        g.add((u, RDFS.label, Literal(lbl_en, lang="en")))
        g.add((u, EX.sdgNumber, Literal(num, datatype=XSD.integer)))
        _add_search_terms(g, u, synonyms)

    realm_definitions = [
        ("terrestrial", "Realm_Terrestrial", "Ekosistem Darat (Terrestrial)", "Terrestrial Realm",
         EX.SDG15, ["terrestrial", "darat", "ekosistem darat"]),
        ("marine", "Realm_Marine", "Ekosistem Laut (Marine)", "Marine Realm",
         EX.SDG14, ["marine", "laut", "perairan", "ekosistem laut"]),
    ]
    realm_lookup: Dict[str, URIRef] = {}
    for key, uri_id, lbl_id, lbl_en, sdg_uri, synonyms in realm_definitions:
        u = EX[uri_id]
        realm_lookup[key] = u
        g.add((u, RDF.type, EX.EcosystemRealm))
        g.add((u, RDF.type, OWL.NamedIndividual))
        g.add((u, RDFS.label, Literal(lbl_id, lang="id")))
        g.add((u, RDFS.label, Literal(lbl_en, lang="en")))
        g.add((u, EX.realmAlignedWithSDG, sdg_uri))
        _add_search_terms(g, u, synonyms)

    # -------------------------------------------------------------------------
    # B. 1. taxonomy_higher.csv
    # -------------------------------------------------------------------------
    rank_to_class = {
        "Class": "TaxonomicClass",
        "Order": "TaxonomicOrder",
        "Family": "TaxonomicFamily",
        "Genus": "TaxonomicGenus",
    }
    higher_class_synonyms = {
        "Mammalia": ["mammalia", "mamalia", "hewan menyusui"],
        "Aves": ["aves", "burung", "unggas"],
        "Reptilia": ["reptilia", "reptil", "hewan melata"],
        "Chondrichthyes": ["chondrichthyes", "ikan bertulang rawan", "hiu dan pari"],
    }
    higher_parent_map: Dict[str, str] = {}
    known_taxa: Set[str] = set()

    for r in _read_csv_rows(base, "taxonomy_higher.csv"):
        tid = r["id"]
        known_taxa.add(tid)
        u = EX[tid]
        cls_name = rank_to_class[r["peringkat"]]
        g.add((u, RDF.type, EX[cls_name]))
        g.add((u, RDF.type, OWL.NamedIndividual))
        g.add((u, RDFS.label, Literal(r["nama"], lang="id")))
        g.add((u, RDFS.label, Literal(r["nama"], lang="en")))
        g.add((u, EX.scientificName, Literal(r["nama"])))
        g.add((u, EX.taxonomicRank, Literal(r["peringkat"])))
        if r["induk"]:
            higher_parent_map[tid] = r["induk"]
            g.add((u, EX.hasDirectParentTaxon, EX[r["induk"]]))
        if r["verifikasi"]:
            g.add((u, EX.verificationStatus, Literal(r["verifikasi"])))
        _add_search_terms(g, u, higher_class_synonyms.get(tid, [r["nama"].lower()]))

    def _infer_species_class_from_genus(genus_id: str) -> str:
        """Menelusuri leluhur genus hingga kelas taksonomi untuk menentukan subkelas Species."""
        curr = genus_id
        visited: Set[str] = set()
        while curr and curr not in visited:
            visited.add(curr)
            if curr == "Mammalia":
                return "MammalSpecies"
            if curr == "Aves":
                return "BirdSpecies"
            if curr == "Reptilia":
                return "ReptileSpecies"
            if curr == "Chondrichthyes":
                return "FishSpecies"
            curr = higher_parent_map.get(curr, "")
        return "Species"

    # -------------------------------------------------------------------------
    # C. 2. species.csv
    # -------------------------------------------------------------------------
    species_rows = _read_csv_rows(base, "species.csv")
    for r in species_rows:
        known_taxa.add(r["id"])

    for r in species_rows:
        sid = r["id"]
        u = EX[sid]
        cls_name = r["kelas_ontologi"]
        g.add((u, RDF.type, EX[cls_name]))
        g.add((u, RDF.type, OWL.NamedIndividual))
        g.add((u, RDFS.label, Literal(r["nama_indonesia"], lang="id")))
        g.add((u, EX.scientificName, Literal(r["nama_ilmiah"])))
        g.add((u, EX.commonNameId, Literal(r["nama_indonesia"])))
        rank_label = "Subspecies" if cls_name == "Subspecies" else "Species"
        g.add((u, EX.taxonomicRank, Literal(rank_label)))

        # Pastikan induk_takson selalu terdefinisi (mis. spesies induk bagi Subspecies)
        parent_id = r["induk_takson"]
        if parent_id:
            if parent_id not in known_taxa:
                known_taxa.add(parent_id)
                parent_uri = EX[parent_id]
                genus_guess = parent_id.split("_")[0]
                inferred_cls = (
                    _infer_species_class_from_genus(genus_guess)
                    if genus_guess in known_taxa
                    else "Species"
                )
                parent_sci_name = parent_id.replace("_", " ")
                g.add((parent_uri, RDF.type, EX[inferred_cls]))
                g.add((parent_uri, RDF.type, OWL.NamedIndividual))
                g.add((parent_uri, RDFS.label, Literal(parent_sci_name, lang="id")))
                g.add((parent_uri, RDFS.label, Literal(parent_sci_name, lang="en")))
                g.add((parent_uri, EX.scientificName, Literal(parent_sci_name)))
                g.add((parent_uri, EX.taxonomicRank, Literal("Species")))
                g.add((parent_uri, EX.verificationStatus, Literal("K")))
                _add_search_terms(g, parent_uri, [parent_sci_name.lower()])
                if genus_guess in known_taxa:
                    g.add((parent_uri, EX.hasDirectParentTaxon, EX[genus_guess]))
            g.add((u, EX.hasDirectParentTaxon, EX[parent_id]))

        if r["ranah"]:
            realm_uri = realm_lookup[r["ranah"].lower()]
            g.add((u, EX.inhabitsRealm, realm_uri))
        if r["status_iucn_terkini"]:
            g.add((u, EX.hasCurrentIUCNStatus, EX[f"IUCN_{r['status_iucn_terkini']}"]))
        if r["sdg"]:
            g.add((u, EX.taxonAlignedWithSDG, EX[r["sdg"]]))
        if r["verifikasi_taksonomi"]:
            g.add((u, EX.verificationStatus, Literal(r["verifikasi_taksonomi"])))
        _add_search_terms(g, u, _split_values(r["search_terms"], sep="|"))

    # -------------------------------------------------------------------------
    # D. 3. protected_areas.csv (+ Province individuals)
    # -------------------------------------------------------------------------
    created_provinces: Set[str] = set()
    for r in _read_csv_rows(base, "protected_areas.csv"):
        u = EX[r["id"]]
        g.add((u, RDF.type, EX[r["kelas_ontologi"]]))
        g.add((u, RDF.type, OWL.NamedIndividual))
        g.add((u, RDFS.label, Literal(r["nama"], lang="id")))
        g.add((u, EX.areaNameId, Literal(r["nama"])))

        if r["provinsi"]:
            prov_id = f"Province_{_slugify(r['provinsi'])}"
            prov_uri = EX[prov_id]
            if prov_id not in created_provinces:
                created_provinces.add(prov_id)
                g.add((prov_uri, RDF.type, EX.Province))
                g.add((prov_uri, RDF.type, OWL.NamedIndividual))
                g.add((prov_uri, RDFS.label, Literal(r["provinsi"], lang="id")))
                _add_search_terms(
                    g,
                    prov_uri,
                    [r["provinsi"].lower(), f"provinsi {r['provinsi'].lower()}"],
                )
            g.add((u, EX.locatedInProvince, prov_uri))

        if r["verifikasi"]:
            g.add((u, EX.verificationStatus, Literal(r["verifikasi"])))
        _add_search_terms(g, u, _split_values(r["search_terms"], sep="|"))
        _add_source_links(g, u, r["source_id"])

    # -------------------------------------------------------------------------
    # E. 4. threats.csv (prefix Threat_ untuk menghindari punning kelas/individu)
    # -------------------------------------------------------------------------
    for r in _read_csv_rows(base, "threats.csv"):
        u = EX[f"Threat_{r['id']}"]
        g.add((u, RDF.type, EX[r["kelas_ontologi"]]))
        g.add((u, RDF.type, OWL.NamedIndividual))
        g.add((u, RDFS.label, Literal(r["label_id"], lang="id")))
        _add_search_terms(g, u, _split_values(r["search_terms"], sep="|"))

    # -------------------------------------------------------------------------
    # F. 5. legal_instruments.csv
    # -------------------------------------------------------------------------
    legal_extra_aliases = {
        "UU_5_1990": ["uu 5 tahun 1990", "uu no. 5 tahun 1990", "uu ksdahe 1990"],
        "UU_32_2024": ["uu 32 tahun 2024", "uu no. 32 tahun 2024", "perubahan uu ksdahe"],
        "PP_7_1999": ["pp 7 tahun 1999", "pp no. 7 tahun 1999", "pengawetan jenis tumbuhan dan satwa"],
        "Permen_LHK_P20_2018": ["permen lhk p.20/2018", "permen lhk no 20 tahun 2018"],
        "Permen_LHK_P92_2018": ["permen lhk p.92/2018", "permen lhk no 92 tahun 2018"],
        "Permen_LHK_P106_2018": ["permen lhk p.106/2018", "permen lhk no 106 tahun 2018", "daftar satwa dilindungi"],
        "Kepmen_KP_18_2013": ["kepmen kp 18/2013", "kepmen kp no 18 tahun 2013", "perlindungan penuh hiu paus"],
        "CITES": ["cites", "konvensi cites", "convention on international trade in endangered species"],
    }
    for r in _read_csv_rows(base, "legal_instruments.csv"):
        lid = r["id"]
        u = EX[lid]
        g.add((u, RDF.type, EX[r["kelas_ontologi"]]))
        g.add((u, RDF.type, OWL.NamedIndividual))
        g.add((u, RDFS.label, Literal(r["judul"], lang="id")))
        g.add((u, EX.instrumentTitle, Literal(r["judul"])))
        if r["tahun"]:
            g.add((u, EX.enactmentYear, Literal(int(r["tahun"]), datatype=XSD.integer)))
        if r["diubah_oleh"]:
            g.add((u, EX.directlyAmendedBy, EX[r["diubah_oleh"]]))
        _add_source_links(g, u, r["source_id"])
        if r["verifikasi"]:
            g.add((u, EX.verificationStatus, Literal(r["verifikasi"])))
        aliases = [lid.replace("_", " ").lower(), r["judul"].lower()] + legal_extra_aliases.get(lid, [])
        _add_search_terms(g, u, aliases)

    # -------------------------------------------------------------------------
    # G. 6. sources.csv
    # -------------------------------------------------------------------------
    source_type_to_class = {
        "Jurnal": "ScientificPublication",
        "Repositori ilmiah": "ScientificPublication",
        "Laporan IUCN": "OfficialReport",
        "Lembar fakta": "OfficialReport",
        "Fact sheet": "OfficialReport",
        "Regulasi": "RegulatoryDocument",
        "Metadata regulasi": "RegulatoryDocument",
        "Berita": "NewsArticle",
        "Rilis pers": "NewsArticle",
        "Infografis": "NewsArticle",
        "Artikel": "NewsArticle",
        "Halaman organisasi": "OrganizationWebpage",
        "Ensiklopedia (merujuk IUCN)": "OrganizationWebpage",
    }
    for r in _read_csv_rows(base, "sources.csv"):
        u = EX[r["source_id"]]
        src_cls = source_type_to_class.get(r["jenis"], "InformationSource")
        g.add((u, RDF.type, EX[src_cls]))
        g.add((u, RDF.type, OWL.NamedIndividual))
        g.add((u, RDFS.label, Literal(r["judul"], lang="id")))
        g.add((u, EX.sourceTitle, Literal(r["judul"])))
        if r.get("judul_asli"):
            g.add((u, EX.sourceOriginalTitle, Literal(r["judul_asli"])))
        if r["penerbit"]:
            g.add((u, EX.publisherName, Literal(r["penerbit"])))
        if r["tahun"]:
            g.add((u, EX.publicationYear, Literal(int(r["tahun"]), datatype=XSD.integer)))
        if r["url"]:
            safe_url = r["url"].replace(" ", "%20")
            g.add((u, EX.sourceUrl, Literal(safe_url, datatype=XSD.anyURI)))
        if r["jenis"]:
            g.add((u, EX.sourceType, Literal(r["jenis"])))

    # -------------------------------------------------------------------------
    # H. 7. assessments.csv (Reifikasi penilaian historis & terkini IUCN)
    # -------------------------------------------------------------------------
    created_orgs: Set[str] = set()
    for idx, r in enumerate(_read_csv_rows(base, "assessments.csv"), start=1):
        taksa_id = r["taksa"]
        cat_code = r["kategori_iucn"]
        year_str = r["tahun"] or "undated"
        rec = EX[f"Assessment_{idx:02d}_{taksa_id}_{cat_code}_{year_str}"]

        g.add((rec, RDF.type, EX.IUCNAssessment))
        g.add((rec, RDF.type, OWL.NamedIndividual))
        g.add((
            rec,
            RDFS.label,
            Literal(
                f"Penilaian IUCN {taksa_id.replace('_', ' ')}: {cat_code} ({r['tahun'] or 'tahun belum diverifikasi'})",
                lang="id",
            ),
        ))
        g.add((EX[taksa_id], EX.hasAssessment, rec))
        g.add((rec, EX.assessesTaxon, EX[taksa_id]))
        g.add((rec, EX.assignsStatus, EX[f"IUCN_{cat_code}"]))
        if r["tahun"]:
            g.add((rec, EX.assessmentYear, Literal(int(r["tahun"]), datatype=XSD.integer)))

        if r["penilai"]:
            org_id = f"Org_{_slugify(r['penilai'])}"
            org_uri = EX[org_id]
            if org_id not in created_orgs:
                created_orgs.add(org_id)
                g.add((org_uri, RDF.type, EX.ConservationOrganization))
                g.add((org_uri, RDF.type, OWL.NamedIndividual))
                g.add((org_uri, RDFS.label, Literal(r["penilai"], lang="en")))
                _add_search_terms(g, org_uri, [r["penilai"].lower()])
            g.add((rec, EX.assessedBy, org_uri))

        _add_source_links(g, rec, r["source_id"])
        if r["catatan"]:
            g.add((rec, EX.notes, Literal(r["catatan"])))
        if r["verifikasi"]:
            g.add((rec, EX.verificationStatus, Literal(r["verifikasi"])))

    # -------------------------------------------------------------------------
    # I. 8. population_estimates.csv (Menjaga multi-estimasi & konflik sumber)
    # -------------------------------------------------------------------------
    for idx, r in enumerate(_read_csv_rows(base, "population_estimates.csv"), start=1):
        taksa_id = r["taksa"]
        year_str = r["tahun"] or "undated"
        rec = EX[f"PopEst_{idx:02d}_{taksa_id}_{year_str}"]

        g.add((rec, RDF.type, EX.PopulationEstimate))
        g.add((rec, RDF.type, OWL.NamedIndividual))
        g.add((
            rec,
            RDFS.label,
            Literal(
                f"Estimasi populasi {taksa_id.replace('_', ' ')}: {r['min']}-{r['max']} ({year_str})",
                lang="id",
            ),
        ))
        g.add((EX[taksa_id], EX.hasPopulationEstimate, rec))
        g.add((rec, EX.estimatesTaxon, EX[taksa_id]))
        if r["min"]:
            g.add((rec, EX.populationMin, Literal(int(r["min"]), datatype=XSD.integer)))
        if r["max"]:
            g.add((rec, EX.populationMax, Literal(int(r["max"]), datatype=XSD.integer)))
        if r["tahun"]:
            g.add((rec, EX.estimateYear, Literal(int(r["tahun"]), datatype=XSD.integer)))
        if r["cakupan"]:
            g.add((rec, EX.populationScope, Literal(r["cakupan"])))
        _add_source_links(g, rec, r["source_id"])
        if r["catatan"]:
            g.add((rec, EX.notes, Literal(r["catatan"])))

    # -------------------------------------------------------------------------
    # J. 9. species_area.csv (Relasi langsung + rekaman bukti berprovenans)
    # -------------------------------------------------------------------------
    for idx, r in enumerate(_read_csv_rows(base, "species_area.csv"), start=1):
        taksa_uri = EX[r["taksa"]]
        area_uri = EX[r["kawasan"]]
        rel_name = r["relasi"]  # occursIn atau soleWildPopulationIn

        # Triple langsung untuk kueri & RDFS subPropertyOf reasoning
        g.add((taksa_uri, EX[rel_name], area_uri))

        # Rekaman bukti untuk menjaga source_id & status verifikasi
        rec = EX[f"Occurrence_{idx:02d}_{r['taksa']}_{r['kawasan']}"]
        g.add((rec, RDF.type, EX.OccurrenceRecord))
        g.add((rec, RDF.type, OWL.NamedIndividual))
        g.add((
            rec,
            RDFS.label,
            Literal(f"Keberadaan {r['taksa'].replace('_', ' ')} di {r['kawasan'].replace('_', ' ')}", lang="id"),
        ))
        g.add((taksa_uri, EX.hasOccurrenceRecord, rec))
        g.add((rec, EX.aboutTaxon, taksa_uri))
        g.add((rec, EX.recordsProtectedArea, area_uri))
        g.add((rec, EX.recordedRelationType, Literal(rel_name)))
        _add_source_links(g, rec, r["source_id"])
        if r["verifikasi"]:
            g.add((rec, EX.verificationStatus, Literal(r["verifikasi"])))

    # -------------------------------------------------------------------------
    # K. 10. species_threat.csv (Relasi langsung + rekaman bukti berprovenans)
    # -------------------------------------------------------------------------
    for idx, r in enumerate(_read_csv_rows(base, "species_threat.csv"), start=1):
        taksa_uri = EX[r["taksa"]]
        threat_uri = EX[f"Threat_{r['ancaman']}"]

        g.add((taksa_uri, EX.threatenedBy, threat_uri))

        rec = EX[f"ThreatRec_{idx:02d}_{r['taksa']}_{r['ancaman']}"]
        g.add((rec, RDF.type, EX.ThreatRecord))
        g.add((rec, RDF.type, OWL.NamedIndividual))
        g.add((
            rec,
            RDFS.label,
            Literal(f"Ancaman {r['ancaman']} pada {r['taksa'].replace('_', ' ')}", lang="id"),
        ))
        g.add((taksa_uri, EX.hasThreatRecord, rec))
        g.add((rec, EX.aboutTaxon, taksa_uri))
        g.add((rec, EX.recordsThreat, threat_uri))
        g.add((rec, EX.recordedRelationType, Literal("threatenedBy")))
        _add_source_links(g, rec, r["source_id"])
        if r["catatan"]:
            g.add((rec, EX.notes, Literal(r["catatan"])))
        if r["verifikasi"]:
            g.add((rec, EX.verificationStatus, Literal(r["verifikasi"])))

    # -------------------------------------------------------------------------
    # L. 11. species_legal.csv (Relasi langsung + rekaman bukti berprovenans)
    # -------------------------------------------------------------------------
    for idx, r in enumerate(_read_csv_rows(base, "species_legal.csv"), start=1):
        taksa_uri = EX[r["taksa"]]
        rel_type = r["jenis_relasi"]
        obj_raw = r["objek"]

        rec = EX[f"LegalRec_{idx:02d}_{r['taksa']}_{_slugify(obj_raw)}"]
        g.add((rec, RDF.type, EX.LegalProtectionRecord))
        g.add((rec, RDF.type, OWL.NamedIndividual))
        g.add((
            rec,
            RDFS.label,
            Literal(f"Status hukum ({rel_type}) {r['taksa'].replace('_', ' ')}: {obj_raw}", lang="id"),
        ))
        g.add((taksa_uri, EX.hasLegalProtectionRecord, rec))
        g.add((rec, EX.aboutTaxon, taksa_uri))
        g.add((rec, EX.recordedRelationType, Literal(rel_type)))

        if rel_type == "protectedBy":
            law_uri = EX[obj_raw]
            g.add((taksa_uri, EX.protectedBy, law_uri))
            g.add((rec, EX.recordsLegalInstrument, law_uri))
        elif rel_type == "listedInCITES":
            appendix_uri = cites_lookup[obj_raw]
            g.add((taksa_uri, EX.listedInCITES, appendix_uri))
            g.add((rec, EX.recordsCITESAppendix, appendix_uri))
        else:
            raise ValueError(f"jenis_relasi tidak dikenali pada species_legal.csv: {rel_type}")

        _add_source_links(g, rec, r["source_id"])
        if r["verifikasi"]:
            g.add((rec, EX.verificationStatus, Literal(r["verifikasi"])))

    return g


# =============================================================================
# 4. VALIDASI LOGIKA T-BOX & KONSISTENSI A-BOX (Kriteria Rubrik Tahap 1)
# =============================================================================
def validate_kg(tbox: Graph, abox: Graph) -> Tuple[List[str], Dict[str, int]]:
    """
    Memvalidasi struktur logika T-Box dan kesesuaian A-Box tanpa kesalahan logika:
      1. Single Root Taxonomy Tree & bebas siklus rdfs:subClassOf.
      2. Bebas siklus rdfs:subPropertyOf & kovariansi domain/range.
      3. Seluruh properti memiliki rdfs:domain dan rdfs:range yang valid.
      4. Properti wajib ex:search_terms terdefinisi dan terisi di A-Box.
      5. Tidak ada class/individual punning maupun entitas tanpa rdf:type.
      6. Seluruh triple A-Box mematuhi domain, range, datatype, dan disjointness T-Box.
    """
    errors: List[str] = []

    # Kumpulkan kelas dan hierarki subclass dari T-Box
    classes: Set[URIRef] = {c for c in tbox.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)}
    sub_map: Dict[URIRef, Set[URIRef]] = defaultdict(set)
    for c, _, p in tbox.triples((None, RDFS.subClassOf, None)):
        if isinstance(c, URIRef) and isinstance(p, URIRef):
            sub_map[c].add(p)

    def get_ancestors(cls: URIRef) -> Set[URIRef]:
        anc: Set[URIRef] = set()
        stack = list(sub_map.get(cls, ()))
        while stack:
            cur = stack.pop()
            if cur == cls:
                errors.append(f"Siklus rdfs:subClassOf terdeteksi pada {cls}")
                continue
            if cur not in anc:
                anc.add(cur)
                stack.extend(sub_map.get(cur, ()))
        return anc

    ancestors_map: Dict[URIRef, Set[URIRef]] = {c: get_ancestors(c) for c in classes}

    # Cek Single Root (semua kelas ex: berakar ke ex:ConservationDomainEntity)
    root_cls = EX.ConservationDomainEntity
    if root_cls not in classes:
        errors.append("Root class ex:ConservationDomainEntity tidak ditemukan di T-Box.")
    else:
        for c in classes:
            if c != root_cls and root_cls not in ancestors_map[c]:
                errors.append(f"Kelas {c} tidak terhubung ke Single Root ex:ConservationDomainEntity.")

    # Kumpulkan properti T-Box
    obj_props: Set[URIRef] = {p for p in tbox.subjects(RDF.type, OWL.ObjectProperty) if isinstance(p, URIRef)}
    dt_props: Set[URIRef] = {p for p in tbox.subjects(RDF.type, OWL.DatatypeProperty) if isinstance(p, URIRef)}
    all_props = obj_props | dt_props

    if EX.search_terms not in dt_props:
        errors.append("Properti data wajib ex:search_terms tidak didefinisikan sebagai owl:DatatypeProperty.")

    prop_domain: Dict[URIRef, URIRef] = {}
    prop_range: Dict[URIRef, URIRef] = {}
    for p in all_props:
        doms = list(tbox.objects(p, RDFS.domain))
        rngs = list(tbox.objects(p, RDFS.range))
        if not doms:
            errors.append(f"Properti {p} tidak memiliki rdfs:domain.")
        else:
            prop_domain[p] = doms[0]
        if not rngs:
            errors.append(f"Properti {p} tidak memiliki rdfs:range.")
        else:
            prop_range[p] = rngs[0]

    # Cek subPropertyOf (bebas siklus + kovariansi domain & range)
    subprop_map: Dict[URIRef, Set[URIRef]] = defaultdict(set)
    for sp, _, sup in tbox.triples((None, RDFS.subPropertyOf, None)):
        if isinstance(sp, URIRef) and isinstance(sup, URIRef):
            subprop_map[sp].add(sup)
            if sup not in all_props:
                errors.append(f"Super-properti {sup} dari {sp} tidak terdefinisi di T-Box.")
            if sp in prop_domain and sup in prop_domain:
                sd, pd = prop_domain[sp], prop_domain[sup]
                if sd != pd and pd not in ancestors_map.get(sd, set()):
                    errors.append(f"Domain {sp} ({sd}) bukan subkelas domain {sup} ({pd}).")
            if sp in obj_props and sp in prop_range and sup in prop_range:
                sr, pr = prop_range[sp], prop_range[sup]
                if sr != pr and pr not in ancestors_map.get(sr, set()):
                    errors.append(f"Range {sp} ({sr}) bukan subkelas range {sup} ({pr}).")

    # Cek OWL 2 DL constraint: properti transitif tidak boleh sekaligus fungsional
    for p in obj_props:
        if (p, RDF.type, OWL.TransitiveProperty) in tbox and (p, RDF.type, OWL.FunctionalProperty) in tbox:
            errors.append(f"Pelanggaran OWL 2 DL: {p} sekaligus TransitiveProperty dan FunctionalProperty.")

    # Kumpulkan pasangan kelas disjoint
    disjoint_pairs: Set[Tuple[URIRef, URIRef]] = set()
    for node in tbox.subjects(RDF.type, OWL.AllDisjointClasses):
        members_head = tbox.value(node, OWL.members)
        if members_head is not None:
            members = list(Collection(tbox, members_head))
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    disjoint_pairs.add((members[i], members[j]))
                    disjoint_pairs.add((members[j], members[i]))

    # Validasi A-Box terhadap T-Box
    ind_types: Dict[URIRef, Set[URIRef]] = defaultdict(set)
    for s, _, o in abox.triples((None, RDF.type, None)):
        if isinstance(s, URIRef) and isinstance(o, URIRef) and o != OWL.NamedIndividual:
            if o not in classes:
                errors.append(f"Kelas {o} pada individu {s} tidak terdefinisi di T-Box.")
            ind_types[s].add(o)
            ind_types[s].update(ancestors_map.get(o, set()))

    # Cek punning (individu A-Box tidak boleh sama dengan URI kelas/properti T-Box)
    for ind in ind_types:
        if ind in classes or ind in all_props:
            errors.append(f"Punning terdeteksi: {ind} dipakai sebagai kelas/properti sekaligus individu.")

    # Cek disjointness per individu
    for ind, types in ind_types.items():
        type_list = list(types)
        for i in range(len(type_list)):
            for j in range(i + 1, len(type_list)):
                if (type_list[i], type_list[j]) in disjoint_pairs:
                    errors.append(
                        f"Pelanggaran disjointness pada {ind}: {type_list[i]} disjoint dengan {type_list[j]}."
                    )

    # Cek seluruh predikat, domain, range, dan keberadaan objek di A-Box
    for s, p, o in abox:
        if str(p).startswith(str(EX)):
            if p not in all_props:
                errors.append(f"Predikat A-Box {p} tidak terdefinisi di T-Box.")
                continue
            expected_dom = prop_domain.get(p)
            if expected_dom and expected_dom not in ind_types.get(s, set()):
                errors.append(f"Domain mismatch: {s} pada predikat {p} bukan anggota {expected_dom}.")
            expected_rng = prop_range.get(p)
            if p in obj_props:
                if not isinstance(o, URIRef):
                    errors.append(f"ObjectProperty {p} menerima literal {o} pada {s}.")
                elif o not in ind_types:
                    errors.append(f"Objek referensi tidak terdefinisi (dangling URI): {o} pada ({s}, {p}).")
                elif expected_rng and expected_rng not in ind_types[o]:
                    errors.append(f"Range mismatch: {o} pada predikat {p} bukan anggota {expected_rng}.")
            elif p in dt_props:
                if not isinstance(o, Literal):
                    errors.append(f"DatatypeProperty {p} menerima non-literal {o} pada {s}.")
                else:
                    if o.language is not None and expected_rng == XSD.string:
                        errors.append(
                            f"Datatype clash: {s} {p} menggunakan langString '@{o.language}' padahal range xsd:string."
                        )
                    elif expected_rng and o.datatype not in (expected_rng, None):
                        errors.append(
                            f"Datatype mismatch pada {s} {p}: {o.datatype} != {expected_rng}."
                        )

    stats = {
        "tbox_triples": len(tbox),
        "abox_triples": len(abox),
        "classes": len(classes),
        "object_properties": len(obj_props),
        "datatype_properties": len(dt_props),
        "subproperty_axioms": sum(len(v) for v in subprop_map.values()),
        "individuals": len(ind_types),
        "search_terms_triples": len(list(abox.triples((None, EX.search_terms, None)))),
    }
    return errors, stats


# =============================================================================
# 5. ENTRYPOINT CLI
# =============================================================================
def main() -> None:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent

    tbox = build_tbox()
    abox = build_abox(data_dir)

    errors, stats = validate_kg(tbox, abox)

    tbox_path = data_dir / "ontology_tbox.ttl"
    abox_path = data_dir / "data_abox.ttl"
    tbox.serialize(destination=str(tbox_path), format="turtle")
    abox.serialize(destination=str(abox_path), format="turtle")

    # Pastikan file hasil serialisasi valid saat diparse ulang oleh rdflib
    Graph().parse(str(tbox_path), format="turtle")
    Graph().parse(str(abox_path), format="turtle")

    print("=== RINGKASAN BUILD T-BOX & A-BOX (TAHAP 1) ===")
    print(f"T-Box output       : {tbox_path} ({stats['tbox_triples']} triples)")
    print(f"A-Box output       : {abox_path} ({stats['abox_triples']} triples)")
    print(f"Jumlah Kelas       : {stats['classes']} (Single Root: ex:ConservationDomainEntity)")
    print(f"Object Properties  : {stats['object_properties']}")
    print(f"Datatype Properties: {stats['datatype_properties']} (termasuk ex:search_terms)")
    print(f"SubPropertyOf      : {stats['subproperty_axioms']} relasi hierarki properti")
    print(f"Individu A-Box     : {stats['individuals']}")
    print(f"Triple search_terms: {stats['search_terms_triples']}")

    if errors:
        print(f"\n[GAGAL VALIDASI] Ditemukan {len(errors)} kesalahan logika:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)
    else:
        print("\n[VALIDASI SUKSES] 0 kesalahan logika T-Box maupun A-Box.")


if __name__ == "__main__":
    main()
