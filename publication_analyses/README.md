# publication_analyses/ — scripts for the paper's figures and tables

This directory holds standalone plotting scripts that produce the paper's figures and tables. Each script uses argparse for input data paths and depends only on standard scientific Python libraries (pandas, matplotlib, seaborn, numpy, scipy, sklearn).

## Subdir → figure/table map

| Subdir | Figures/Tables produced | Script |
|---|---|---|
| `patent_stats/` | Fig 2 (dataset overview); SFig 1 (assay/meta composition); SFig 2-4 (embedding correlations, MI, PCA) | `plot_dataset_overview.py`, `plot_embedding_correlations.py` |
| `investigate_chemical_diversity_for_design/` | Fig 2 chemical-diversity panel | `plot_chemical_diversity.py` |
| `ablation/` | Fig 3 model performance + ablation | `plot_ablation_fig3.py` |
| `ACVR1C_val/` | Fig 4 (ACVR1C data-efficiency) + SFig 10 | `plot_data_efficiency_fig4.py`, `plot_acvr1c_sfig9.py` (filename retains an earlier figure number) |
| `roche_val/` | Fig 4 (JAK1 data-efficiency) + zero-shot JAK1 table | `plot_data_efficiency_fig4.py`, `table_zeroshot_jak1.py` |
| `deep_feature_importance/` | Fig 5 IG attribution maps | `compute_integrated_gradients.py` |
| `chem_mod_walk_exp/` | Fig 6 greedy beam modification scan | `plot_mod_enhancer_final_graph_helm.py`, `mod_enhancer_closed_world_clean_helm.py`, `generate_mod_enhancer_aux_inputs.py` |
| `OligoFormer/` | SFig 6-8 benchmark and concentration-correlation panels | `plot_oligoformer_efficacy.py`, `plot_benchmark_comparison.py`, `plot_inter_dataset_validation.py` |
| `APP_Val/` | Zero-shot APP table | `table_zeroshot_app.py` |

## QC-filtered CMsiRNAdb data

The [compressed CSV](cmsirnadb_eval/data/cm_invitro_v3.csv.gz) contains the 31,889 in-vitro records used for the CM comparison. Read it directly with pandas. Its `chemistry_schema` column selects 40 channels per strand during preprocessing. Training on these 80-channel duplex inputs requires matching weights.

To rebuild from the original inputs, install FENNEC and run from the repository root:

```bash
python publication_analyses/cmsirnadb_eval/prepare_cm.py CMsiRNA_data_update.tsv train_data_v1.3.1.7_all.csv gene_mrna_sequences.json cm_invitro_v3.csv.gz
```

The transcript JSON supplies the frozen sequences and CDS coordinates for target-site filtering. The v1.3.1.7 corpus supplies the guide and patent overlap flags. The script prints retained and excluded row counts.

To render the CM additions to Fig. 3E–F (transfer), S2 (intake and QC), and S12 (chemistry ranking), run:

```bash
python publication_analyses/cmsirnadb_eval/plot_publication.py --out figures
```

The bundled plot data contain intake counts, the seven plotted transfer means and error bars, and per-sequence chemistry-ranking scores from the December 13 rebuild. The renderer computes the S12 intervals by resampling genes.

## Known gaps

1. **Patent OCR pipeline** (Fig 2 upstream data) is not shipped.
2. **SFig 9** (greedy beam schematic) has no generating script in this repo.
3. **AHSA1 validation data** (Fig 7) is not shipped in this repo; it is distributed with the Zenodo deposit below.
4. **Dataset, AHSA1 validation data, and model weights** are on Zenodo: [10.5281/zenodo.21824464](https://zenodo.org/records/21824464).

## Running these scripts

1. Install the fennec environment (see repo root `README.md`).
2. Download the dataset and weights from Zenodo.
3. Each script accepts `--help` for usage; pass your local data paths via CLI arguments.
