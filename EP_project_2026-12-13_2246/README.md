# Deep learning for ectopic pregnancy prediction: complete project

Sameer Khaliqi, MSc in Artificial Intelligence, Afghan International Islamic University. Packed on 13 December 2026 at 22:46 (Kabul time). In this version the paper, the slide titles and the speaker notes were reworded to read more naturally; every number, table and figure is unchanged.

Phase 1 trains and tunes five deep learning architectures (MLP, ResNet, DCN-V2, FT-Transformer, TabNet) on a public Brazilian dataset and compares them with logistic regression. Phase 2 is simulated on a synthetic Afghan cohort built from the published figures of a Kabul case-control study, because Afghan records are not yet available.

## What is in this folder

| Folder | What it holds |
|---|---|
| `slides/` | The presentation: `EP_slides_offline.html` (presents offline, with every animation), `EP_slides.pdf` (all 25 slides, every step shown), `EP_speaker_notes.md`, and `source/` (slide files, figures, credits and the scripts that drew the charts) |
| `presenter_guide/` | The explanations: what every slide shows and what to say, AUROC, log-loss and calibration in plain words, each model explained simply, likely examiner questions and a glossary (PDF, Word and Markdown) |
| `paper/` | The research paper as PDF and Word, and its three result figures |
| `demo/` | The live demo: `EP_live_demo.html` (offline page with the trained models and the synthetic Afghan cohorts), two Colab notebooks, and `source/` to rebuild them |
| `code/` | `EP_Phase1_Phase2_synthetic.ipynb`, the one notebook that produces every result, its two Python modules, and `tools/` for checking the saved models without PyTorch |
| `results/` | Everything the Colab run of 7 December 2026 saved: trained models, tables, figures, synthetic datasets |
| `data/` | The Brazilian dataset (CC0) and its source note |

## Presenting the slides

**Offline (recommended at the venue).** Double-click `slides/EP_slides_offline.html`. It opens in Chrome, Edge or Firefox, needs no internet, and keeps the animations and the click-by-click builds.

| Key | Action |
|---|---|
| → , Space, Page Down, or click on the right of the screen | Next step or next slide |
| ← , Page Up, or click on the left | Back one step |
| F | Full screen |
| N | Show or hide the speaker notes for the current slide |
| Home / End | First / last slide |

Slides 2, 3, 4, 7, 11, 12 and 18 build step by step: press → once for each step (the presenter guide lists how many). Adding `#12` to the end of the file's address opens slide 12 directly.

**PDF.** `slides/EP_slides.pdf` shows every slide with all its steps visible. Use it for printing, for sending, or as a backup.

**Online.** The editable deck is at https://claude.ai/artifact/6Li5oG8YNRLiTSEqQ9DGYX, private to you until you share it. Its page can also present, show the speaker notes and export other formats.

## The live demo

Double-click `demo/EP_live_demo.html`. It runs offline: the six trained models and the four synthetic Afghan cohorts are inside the page.

- Click the woman's risk factor, symptoms, first ultrasound and hCG result; every model's risk updates at once.
- A demonstration that works well: clear ectopic signs (about 99%), intrauterine pregnancy seen (below 0.3%), inconclusive scan without a risk factor (1–3%), inconclusive scan with a risk factor (the models disagree, 36–73%), then a patient the audience suggests.
- Scroll down to "Phase 2 on synthetic Afghan data (simulated)": pick Scenario A or B, pick a random synthetic woman to compare her true risk with each model, and run Step B with 50 and then 500 local records.
- The five Step C deep models appear after loading `phase2_models.json`, made once by `demo/EP_phase2_export_colab.ipynb` in Colab (upload `results/phase1_models.pt` when asked).
- To show the PyTorch networks themselves, run `demo/EP_live_demo_colab.ipynb` in Colab and upload `results/phase1_models.pt`; it must print "Self-check passed."

The demo is for research and teaching only, not for clinical decisions. Its risks assume the Brazilian setting (8.5% ectopic pregnancy).

## Reproducing the results

1. Upload `code/EP_Phase1_Phase2_synthetic.ipynb` to Colab, choose a T4 GPU runtime, then Runtime → Run all. The reported run took 66 minutes.
2. The notebook downloads the Brazilian data from Harvard Dataverse and checks its MD5; if the download fails, upload `data/brazil_ectopic.xlsx` first.
3. At the end it saves `results.zip`, with the same files as `results/` here.

Checks that need no GPU (Python 3 with numpy, pandas, scipy, scikit-learn and openpyxl), run from this folder:

- `python code/tools/verify_saved_models.py` rebuilds the five networks from `results/phase1_models.pt` and recomputes their test metrics on the 499 held-out women.
- `python demo/source/build_phase2_assets.py` and `python demo/source/build_demo.py` rebuild the demo page from the results.

## Key result files

| File | Contents |
|---|---|
| `results/phase1_test_results.csv` | Phase 1 test metrics for every model (AUROC with 95% CI, Brier score, calibration) |
| `results/phase1_tuning_trials.csv`, `results/phase1_best_configs.json` | Every random-search trial and the settings selected |
| `results/phase1_models.pt` | The five trained Phase 1 networks |
| `results/kabul_fidelity_check.csv`, `results/kabul_adjusted_or_check.csv` | The synthetic Kabul data against the published figures |
| `results/phase2_stepA.csv`, `results/phase2_stepB_*.csv`, `results/phase2_stepC_*.csv` | Phase 2: unchanged models, recalibration, transfer learning |
| `results/synthetic_afghan_*.csv` | The synthetic Afghan cohorts |
| `results/summary.json` | Software versions, runtime, checksums and the main results |

## Figure credits and licences

The medical figures on slides 2, 3, 4 and 7 are freely licensed images from Wikimedia Commons, cropped, with numbers, rings and labels added. Details are in `slides/source/figure_credits.txt`. The ROC curve on slide 12 was recomputed from the 499 test women; the calibration curves beside it are illustrations drawn from the study's calibration slopes. The fonts Montserrat and Open Sans are embedded under the SIL Open Font License (`slides/fonts_license/`).

The scripts in `slides/source/scripts/` record how the slide figures, the speaker notes (`notes_v2.py`), the guide and this package were built; the folder paths inside them point to the machine they were run on.

## Notes

- No Afghan patient data were used. Every Afghan record is synthetic, generated from the published aggregate figures of Atta et al. (2021).
- Phase 2 results come from a simulation and say nothing yet about real Afghan patients.
- The Brazilian data are CC0; cite Savaris (2021) and Link et al. (2023) as in the paper.
