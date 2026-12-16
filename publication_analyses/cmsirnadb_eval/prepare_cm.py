"""Rebuild the QC-filtered CMsiRNAdb CSV used in the publication comparison."""
import argparse
import json
import re
import sys
from pathlib import Path

import edlib
import pandas as pd

from fennec.chemistry_encoding import encode_chemistry
from fennec.convert_cmsirnadb import BACKBONE_TOKENS, reverse_strand, strand_schema, strand_to_fennec

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "helper_scripts"))
from add_mrna_sequences import find_utr_regions, get_mrna_from_local_cache


UTR_LEN = 100
SCHEMA = "terminal_v3"

# Animal / in-vivo contexts: excluded, this is an in-vitro comparison.
IN_VIVO = re.compile(r"mice|rat\b|macaque liver|monkey liver|mouse$|Macaca fascicularis$"
                     r"|Mus musculus$|crab|in vivo|transgenic", re.I)
CM_CELL_MAP = {
    "Hela": "HeLa", "Be(2)C cell line": "BE(2)C", "BE(2)-C": "BE(2)C", "COS7": "Cos-7",
    "Neuro2A cell line": "Neuro2A", "Primary human hepatocytes": "PHH",
    "Primary Human Hepatocytes": "PHH", "Primary Cynomolgus Monkey Hepatocytes": "PCH",
    "Primary Monkey Hepatocytes": "PCH", "Primary Macaque Hepatocytes": "PCH",
    "Primary mouse hepatocytes": "PMH",
}


SITE_MAX_ED = 6         # edlib(revcomp(guide), mRNA)
PAIR_MAX_ED = 6         # edlib(guide, revcomp(passenger))
MIN_STRAND_NT = 16
MAX_CONC_NM = 100.0     # above this the manuscript excludes as non-physiological
QC_DROPS = ("qc_no_site", "qc_concentration", "qc_pairing", "qc_short_strand")
_COMP = str.maketrans("ACGUTacgut", "UGCAAugcaa")


def bare_rna(s) -> str:
    """Strip to plain ACGU, uppercased, T->U. Chemistry notation is handled elsewhere."""
    return re.sub(r"[^ACGU]", "", str(s).upper().replace("T", "U"))


def revcomp_rna(s) -> str:
    return bare_rna(s).translate(_COMP)[::-1]


def edit_distance(query: str, target: str, infix: bool) -> int:
    """edlib distance; infix=True searches `query` anywhere within `target` (HW mode)."""
    if not query or not target:
        return 10 ** 6
    return edlib.align(query, target, mode="HW" if infix else "NW", task="distance")["editDistance"]


def norm_seq(s) -> str:
    return str(s).upper().replace("T", "U").strip()


def norm_patent(s) -> str:
    return str(s).upper().replace("-", "").strip()


def parse_conc_nM(raw):
    m = re.match(r"\s*([\d.]+)\s*([munp]?)\s*M", str(raw).strip(), re.I)
    if not m:
        return None
    return float(m.group(1)) * {"m": 1e6, "u": 1e3, "n": 1.0, "p": 1e-3, "": 1.0}[m.group(2).lower()]


def parse_hours(raw):
    m = re.search(r"([\d.]+)", str(raw))
    return float(m.group(1)) if m else None


def encodable(notation: str) -> bool:
    try:
        encode_chemistry(notation, schema=SCHEMA)
        return True
    except ValueError:
        return False


def build_cm(tsv, our_guides, our_patents, cache):
    cm = pd.read_csv(tsv, sep="\t", low_memory=False, dtype=str, keep_default_na=False)
    cm.columns = [c.strip() for c in cm.columns]
    drops = {k: 0 for k in ("in_vivo", "label", "no_chemistry", "chem_refused", "too_long",
                            "not_encodable", "no_mrna", "no_raw_sequence") + QC_DROPS}
    rows = []
    for r in cm.itertuples(index=False):
        if IN_VIVO.search(str(r.Cell_Type)):
            drops["in_vivo"] += 1
            continue
        inh = pd.to_numeric(pd.Series([r.Inhibition]), errors="coerce").iloc[0]
        if pd.isna(inh) or not (-50 <= inh <= 150):
            drops["label"] += 1
            continue
        if not str(r.Modification_Types_Antisense_strand).strip() or \
           not str(r.Modification_Types_Sense_strand).strip():
            drops["no_chemistry"] += 1
            continue
        guide, _, _ = strand_to_fennec(r.Modification_Types_Antisense_strand)
        passenger, _, _ = strand_to_fennec(r.Modification_Types_Sense_strand)
        if not guide or not passenger:
            drops["chem_refused"] += 1
            continue
        if any(len([t for t in s.split() if t not in BACKBONE_TOKENS]) > 24 for s in (guide, passenger)):
            drops["too_long"] += 1
            continue
        passenger = reverse_strand(passenger)
        if not (encodable(guide) and encodable(passenger)):
            drops["not_encodable"] += 1
            continue
        if not norm_seq(r.Antisense_seqence) or not str(r.Sense_seqence).strip():
            drops["no_raw_sequence"] += 1
            continue
        # --- manuscript QC, applied after the encoding gates so their counts are
        # unchanged from the pre-QC build and the two reports stay comparable.
        guide_nt = bare_rna(r.Antisense_seqence)
        passenger_nt = bare_rna(r.Sense_seqence)
        if len(guide_nt) < MIN_STRAND_NT or len(passenger_nt) < MIN_STRAND_NT:
            drops["qc_short_strand"] += 1
            continue
        if edit_distance(guide_nt, revcomp_rna(passenger_nt), infix=False) > PAIR_MAX_ED:
            drops["qc_pairing"] += 1
            continue
        conc_nM = parse_conc_nM(r.Concentration)
        if conc_nM is not None and conc_nM > MAX_CONC_NM:
            drops["qc_concentration"] += 1
            continue

        hit = get_mrna_from_local_cache(str(r.Target_Gene).upper(), cache)
        seq = (hit[0] if isinstance(hit, tuple) else hit) if hit else None
        if not seq:
            drops["no_mrna"] += 1
            continue
        if edit_distance(revcomp_rna(guide_nt), bare_rna(seq), infix=True) > SITE_MAX_ED:
            drops["qc_no_site"] += 1
            continue
        cds = hit[1:3] if isinstance(hit, tuple) and len(hit) >= 3 else (None, None)
        five, three = find_utr_regions(seq, *cds)[:2]
        cell = CM_CELL_MAP.get(str(r.Cell_Type).strip(), str(r.Cell_Type).strip())
        rows.append({
            "patent_id": r.patent_ID, "table_title": f"CMsiRNAdb {r.ID}",
            "gene_target_symbol_name": str(r.Target_Gene).upper(),
            "gene_target_species": "Homo sapiens", "Duplex_ID": r.ID,
            "cell_line_donor": cell, "siRNA_concentration": conc_nM,
            "mRNA_remaining_pct": 100.0 - float(inh),
            "mRNA_remaining_stdev": pd.to_numeric(pd.Series([r.SD]), errors="coerce").iloc[0],
            "data_type_note": "cmsirnadb", "Transfection_method": "Not specified",
            "Duration_after_transfection_h": parse_hours(r.Time_of_administration),
            "siRNA_passenger": r.Sense_seqence, "siRNA_unmodified": norm_seq(r.Antisense_seqence),
            "siRNA_guide": r.Antisense_seqence, "concentration_unit": "nM",
            "siRNA_list": guide, "siRNA_passenger_list": passenger, "mRNA": seq,
            "siRNA": norm_seq(r.Antisense_seqence),
            "mRNA_five_prime": (five or "")[:UTR_LEN], "mRNA_three_prime": (three or "")[:UTR_LEN],
            "chemistry_schema": SCHEMA,
            "strand_schema_needed": "terminal_v3" if "terminal_v3" in
                                    (strand_schema(guide), strand_schema(passenger)) else "terminal_v2",
            "dose_defaulted": conc_nM is None,
            "duration_defaulted": parse_hours(r.Time_of_administration) is None,
            "cm_novel_guide": norm_seq(r.Antisense_seqence) not in our_guides,
            "cm_novel_patent": norm_patent(r.patent_ID) not in our_patents,
        })
    return pd.DataFrame(rows), drops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tsv", help="CMsiRNA_data_update.tsv from CMsiRNAdb")
    parser.add_argument("corpus", help="FENNEC v1.3.1.7 all-record CSV for guide and patent overlap flags")
    parser.add_argument("cache", type=Path, help="Frozen gene_mrna_sequences.json with sequences and CDS coordinates")
    parser.add_argument("output", help="Output CSV path (use .csv.gz for gzip)")
    args = parser.parse_args()
    ours = pd.read_csv(args.corpus, usecols=["siRNA", "siRNA_unmodified", "patent_id"], low_memory=False)
    guides = set(ours.siRNA.dropna().map(norm_seq)) | set(ours.siRNA_unmodified.dropna().map(norm_seq))
    patents = set(ours.patent_id.dropna().map(norm_patent))
    rows, drops = build_cm(args.tsv, guides, patents, json.loads(args.cache.read_text()))
    rows.to_csv(args.output, index=False)
    print(json.dumps({"retained": len(rows), "excluded": drops}, indent=2))


if __name__ == "__main__":
    main()
