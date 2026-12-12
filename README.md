<p align="center"><strong>BREAST SURGERY &nbsp; / &nbsp; MULTIMODAL RESEARCH</strong></p>

<h1 align="center">Axillary Nodal Burden Before Surgery</h1>

<p align="center">No involved nodes &nbsp; · &nbsp; One or two &nbsp; · &nbsp; Three or more</p>

A preoperative record can contain a chart, an axillary ultrasound report, core biopsy findings and breast MRI. This project studies how well those sources distinguish three levels of nodal involvement across hospitals. The surgical node count supplies the reference category and stays outside the model input.

The study is a feasibility analysis. The manuscript reports no use of patient records. This repository contains neither clinical records nor model weights and is intended for research only.

### From record to risk

| Stage | What happens |
| --- | --- |
| Record assembly | Structured measurements become short report sections. Available biopsy and MRI images enter as separate image blocks. |
| Training | Each development case has 48 views per epoch. Training varies document availability, report style, units and image appearance. A gradient reversal layer discourages reliance on site identity. |
| Ordinal estimation | Two ordered cut points turn one risk score into probabilities for the three categories. The model reads the record before the auxiliary note target. |
| Evaluation | Five folds preserve site representation. Each development case receives one held-out estimate. Fold probabilities are averaged for external and silent-phase evaluation. |

### Prepare a study

Run commands from the `code` directory in a Python 3.14 environment.

```sh
python -m pip install -r requirements.txt
```

Place compatible Qwen2.5-VL weights, configuration, tokenizer and image processor in `weights/`. The loader reads local files. In `design.yaml`, the `paper` section defines cohort sizes and operating thresholds. The `engineering` section controls optimization, image handling and other implementation choices.

Use one de-identified JSON object per line in `records.jsonl`. The field definitions live in `registry.py`.

| Fields | Representation |
| --- | --- |
| `key`, `site`, `phase`, `week` | Unique integer study key, site code, phase and integer week. Implementation weeks are relative to crossover. |
| `age`, `diameter`, `cortex`, `grade` | Years, two lengths in millimetres and grade 1–3 |
| `female`, `right`, `ductal`, `er`, `her2`, `suspicious` | Boolean fields |
| `ki67`, `enhancement` | Percentage from 0 to 100 and normalized value from 0 to 1 |
| `biopsy_sha256`, `mri_sha256` | Optional lowercase image digests. Omit unavailable images or use null. |
| `nodes` | Nonnegative postoperative node count |

Accepted phases are `development`, `external`, `usual`, `silent` and `open`. Match site codes and accrual counts to the study design. Store each de-identified, single-frame grayscale or RGB PNG in `images/` under its SHA-256 digest followed by `.png`. The loader checks file contents before resizing. Remove identifying metadata and burned-in labels before preparing the files.

### Run and compare

```sh
python balance.py records.jsonl balance.json
python study.py train records.jsonl --folder runs
python study.py suite records.jsonl --folder comparisons
python figures.py comparisons
```

The balance report summarizes case mix, fold sizes and retained sources. Use `train` for one configuration or `suite` for the component comparisons. To resume an interrupted run, repeat the training command with `--resume` and the same inputs.

Each run writes cohort counts to `composition.json` and variant results to `analysis.json`. Read discrimination alongside calibration, operating characteristics and performance by site. The high-burden threshold is 0.095 and the any-involvement threshold is 0.304. Thresholds derived from development folds are reported separately.

<details>
<summary>Reader sessions, pathway analysis and manuscript checks</summary>

Use `python audit.py plan records.jsonl runs` to prepare the reader schedule. The `readers`, `notes` and `pathway` actions read separate observation files from the run folder. See `panel.py` and `pathway.py` for their record definitions.

With Poppler installed, `python manuscript.py manuscript.pdf review.json --records records.jsonl` checks the source document and compares registry counts against Table 1. The comparison leaves the records unchanged.

</details>
