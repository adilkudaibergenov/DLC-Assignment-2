![Operation Night Shift — Phishing URLs and HDFS log anomalies](night-shift.svg)

**Deep Learning in Cybersecurity** · Assignment 2 · CS-2403  
[Adil Kudaibergenov](https://github.com/adilkudaibergenov) and [Sanzhar Almasov](https://github.com/san612m) · Astana IT University

We tested whether two neural networks could catch more incidents without raising more false alarms. A character CNN screened **34,963 URLs** for phishing. A GRU checked event sequences from **22,500 HDFS blocks** for anomalies. We compared each model with logistic regression.

[Notebooks](#notebooks) · [Test results](#test-results) · [Run the detectors](#run-the-detectors) · [Reproduce the study](#reproduce-the-study) · [CISO brief](results/task5/ciso_brief.txt)

## Notebooks

Select a notebook title to view its saved outputs on GitHub, or choose **Open in Colab** to work with it in Google Colab. You can review the results without rerunning the cells.

| Task | Notebook | Colab | Evidence |
|:---|:---|:---|:---|
| 01 | [URL data and TF-IDF baseline](notebooks/01_urls_baseline.ipynb) | [Open in Colab](https://colab.research.google.com/github/adilkudaibergenov/DLC-Assignment-2/blob/main/notebooks/01_urls_baseline.ipynb) | [Domain overlap](results/task1/overlap.csv) · [Format check](results/task1/url_format_check.csv) |
| 02 | [Character CNN](notebooks/02_char_cnn.ipynb) | [Open in Colab](https://colab.research.google.com/github/adilkudaibergenov/DLC-Assignment-2/blob/main/notebooks/02_char_cnn.ipynb) | [Learning curves](results/task2/cnn_learning.png) · [Confusion matrix](results/task2/cnn_confusion.png) |
| 03 | [Red team and error analysis](notebooks/03_redteam.ipynb) | [Open in Colab](https://colab.research.google.com/github/adilkudaibergenov/DLC-Assignment-2/blob/main/notebooks/03_redteam.ipynb) | [Scored examples](results/task3/redteam_scored.csv) · [Error counts](results/task3/task3_summary.json) |
| 04 | [HDFS sequences and GRU](notebooks/04_hdfs_rnn.ipynb) | [Open in Colab](https://colab.research.google.com/github/adilkudaibergenov/DLC-Assignment-2/blob/main/notebooks/04_hdfs_rnn.ipynb) | [Order test](results/task4/order_test.csv) · [Three cases](results/task4/hdfs_cases.csv) |
| 05 | [Detector handover](notebooks/05_handover.ipynb) | [Open in Colab](https://colab.research.google.com/github/adilkudaibergenov/DLC-Assignment-2/blob/main/notebooks/05_handover.ipynb) | [Forecast](results/task5/forecast.csv) · [Prediction checks](results/task5/handover_checks.csv) |

## Test results

The CNN caught **eight more phishing URLs** than the TF-IDF baseline with the same five false alarms. The GRU caught **three more anomalies** than the count baseline. Both log detectors sent 673 blocks for review.

| Detector | AP | F1 | Misses | False alarms |
|:---|---:|---:|---:|---:|
| TF-IDF + LR | 0.99946 | 0.99801 | 54 | 5 |
| [Character CNN](results/task2/url_test.csv) | 0.99926 | 0.99828 | 46 | 5 |
| Event counts + LR | 0.98594 | 0.98348 | 4 | 18 |
| [GRU](results/task4/hdfs_test.csv) | 0.99928 | 0.98799 | 1 | 15 |

Average precision (AP) measures ranking across thresholds. F1 and the error counts use each model’s own threshold, selected by maximum validation F1. The split seed was 42. URLs were grouped by domain and HDFS traces by block ID.

**Where the detectors struggled**

- **Unfamiliar links.** The CNN flagged all ten fictional examples, including all five legitimate ones. It missed none of the five phishing scenarios. On this small sample, simply flagging every row produced identical decisions.
- **New log sequences.** Only 858 test blocks had sequences absent from training. They accounted for 12 of the GRU’s 15 false alarms and its only miss.
- **Event order.** Shuffling events within each block left all count vectors unchanged. GRU average precision fell from 0.99928 to 0.04287.

<details>
<summary><strong>View the learning curves for both models</strong></summary>

### Character CNN

The best validation checkpoint was epoch 4. Training continued for two more epochs.

![CNN training loss and validation average precision](results/task2/cnn_learning.png)

### HDFS GRU

The best validation checkpoint was epoch 9 of 10.

![GRU training loss and validation average precision](results/task4/gru_learning.png)

</details>

## Run the detectors

**The Moodle submission includes the trained models and sample inputs.** A public clone contains the code, notebooks and selected results. To run a fresh clone, first [rebuild the model files](#reproduce-the-study).

From the extracted project root, use a clean Python 3.11 environment. [The prediction script](predict.py) needs PyTorch and the standard library. The [pinned dependencies](requirements.txt) cover the full local workflow.

```bash
python -m pip install -r requirements.txt
python predict.py results/task3/redteam_urls.csv url_predictions.csv
python predict.py examples/hdfs_20.csv hdfs_predictions.csv
python -m unittest -v test_cli
```

The saved run reproduced **30 of 30 decisions** across the two input files. [Four automated tests](test_cli.py) cover event parsing, URL batches, empty files with a header and invalid inputs.

| UTF-8 CSV column | Model | Positive class | Validation cutoff |
|:---|:---|:---|---:|
| `url` | Character CNN | Phishing | 0.25954 |
| `events` | GRU | Anomalous block | 0.90006 |

Use exactly one input column from the table. Keep other metadata columns as needed. The script preserves row order and adds `score` and `alert`. An alert fires when the score reaches the full-precision cutoff stored in the model configuration.

<details>
<summary><strong>Input format and live demonstration</strong></summary>

- Enter one URL string per row or an ordered sequence of space-separated event IDs such as `E5 E22 E5`. Quote any CSV field containing commas.
- Replace the example input paths with the instructor’s files and choose new output names. A successful run replaces an existing destination file. The input and output paths must differ.
- Check the row count and number of alerts printed by the script. Use `--models` to select a different checkpoint directory.
- Keep instructor files and their predictions private. Handle URLs as offline text only. Never visit, resolve or register them.

</details>

## Reproduce the study

Use a fresh working directory and a separate kernel for each notebook. Keep checkpoints, configuration files and split indices from the same run together. The original Colab package versions appear in the [CNN configuration](results/task2/cnn_config.json) and [GRU configuration](results/task4/gru_config.json).

| Dataset | Local path | First used |
|:---|:---|:---|
| [PhiUSIIL · UCI](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) | `data/PhiUSIIL_Phishing_URL_Dataset.csv` | Task 1 |
| [HDFS v1 · Loghub](https://zenodo.org/records/8196385) | `data/HDFS_v1.zip` | Task 4 |

<details>
<summary><strong>Notebook order, Colab inputs and local file placement</strong></summary>

1. Run **01** on the URL CSV. The notebook inverts the source labels so phishing is 1. Keep `task1_artifacts.zip` in the project root.
2. Run **02** with the same CSV and the Task 1 archive. In Colab, place both files at the root of `task2_inputs.zip` and upload that archive. Save `task2_artifacts.zip`.
3. Run **03** with `task2_artifacts.zip` and [the synthetic input CSV](results/task3/redteam_urls.csv). The notebook exports `task3_artifacts.zip`. Section 5.1 checks the decisions against an always-alert rule.
4. Run **04** with the intact HDFS archive. The notebook reads three preprocessed tables and exports `task4_artifacts.zip`. Keep the twenty sampled blocks in their original order.
5. For **05**, copy the files below from the corresponding archives and run locally from the project root or `notebooks/`. In Colab, use the matching private `task5_inputs.zip`. The notebook checks both prediction files and exports `task5_artifacts.zip`.

| Archive | Destination | Files |
|:---|:---|:---|
| Task 1 | `models/` | `url_baseline.joblib`, `url_baseline.json` |
| Task 2 | `models/` | `cnn.pt`, `cnn_config.json` |
| Task 2 | `results/task2/` | `url_test.csv` |
| Task 3 | `results/task3/` | `redteam_urls.csv`, `redteam_scored.csv` |
| Task 4 | `models/` | `gru.pt`, `gru_config.json`, `count_baseline.joblib` |
| Task 4 | `results/task4/` | `hdfs_test.csv` |
| Task 4 | `examples/` | `hdfs_20.csv`, `hdfs_20_reference.csv` |

The URL baseline contains its fitted vectorizer. The count baseline uses the vocabulary and cutoff in `gru_config.json`. The prediction script loads only the neural models. Keep datasets and private packages out of the public repository.

</details>

## Team

| Contributor | Work | Pull requests |
|:---|:---|:---|
| [Adil Kudaibergenov](https://github.com/adilkudaibergenov) | URL experiments, error analysis, prediction script and forecasts | [#1](https://github.com/adilkudaibergenov/DLC-Assignment-2/pull/1) · [#3](https://github.com/adilkudaibergenov/DLC-Assignment-2/pull/3) · [#5](https://github.com/adilkudaibergenov/DLC-Assignment-2/pull/5) |
| [Sanzhar Almasov](https://github.com/san612m) | HDFS experiments, CLI tests, dependencies and run instructions | [#2](https://github.com/adilkudaibergenov/DLC-Assignment-2/pull/2) · [#4](https://github.com/adilkudaibergenov/DLC-Assignment-2/pull/4) |

OpenAI Codex assisted with code, synthetic examples, analysis, verification and documentation. Appendix B of the submitted report lists individual commits and describes AI use.
