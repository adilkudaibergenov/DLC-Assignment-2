# Operation Night Shift
**Deep Learning in Cybersecurity · Assignment 2 · CS-2403**  
Adil Kudaibergenov and Sanzhar Almasov

A character CNN scores URL strings. A GRU scores ordered sequences of HDFS events. In both tasks, 1 denotes the positive class. The models use independent thresholds selected by maximum validation F1.

## Run the saved detectors

Use Python 3.11 in a clean environment. The command-line script needs only PyTorch and the standard library. For the full workflow, install the versions in `requirements.txt` in a virtual environment. The original Colab versions appear in the exported model configurations. The local requirements describe the tested CPU environment.

```bash
python -m pip install -r requirements.txt
python predict.py results/task3/redteam_urls.csv url_predictions.csv
python predict.py examples/hdfs_20.csv hdfs_predictions.csv
python -m unittest -v test_cli
```

Run these commands from the extracted project folder, where `predict.py` sits beside `models/`. The private handover package already contains the checkpoints and sample inputs. A public checkout omits private weights and HDFS samples. Reproduce them with the notebook steps below or use the private submission.

| Input | Expected content | Saved model |
|---|---|---|
| `url` | Raw text, one URL per row | `models/cnn.pt` and `models/cnn_config.json` |
| `events` | Space-separated IDs such as `E5 E22 E5` | `models/gru.pt` and `models/gru_config.json` |

Provide a UTF-8 CSV with one of the two headers. Quote any field containing commas, including a bracketed event list. Extra columns and row order are preserved. The script adds `score` and `alert`. An alert fires at or above the saved threshold. The output replaces an existing destination CSV after a successful run. Choose a different filename from the input. The optional `--models` flag selects a different checkpoint directory.

For the live defence, substitute each instructor input path and a new output filename in the commands above. Check the row and alert totals printed by the script. Keep case files and case predictions private. Use URL text offline only. Never resolve, visit or register domains from these inputs.

## Notebook order and data placement

Use a separate kernel per notebook. The executed copies preserve the original experiment. For reproduction, use a fresh working folder, keep seeds fixed and let each training notebook finish once. The private Task 5 kit supports standalone inference and includes notebook 05. The full project adds notebooks 01–04.

1. **01_urls_baseline.ipynb** — Download [PhiUSIIL from UCI](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) and place `PhiUSIIL_Phishing_URL_Dataset.csv` in `data/`. This step writes `task1_artifacts.zip` at the project root. Retain the original split indices. The source labels are inverted once for phishing detection.
2. **02_char_cnn.ipynb** — Use the same CSV and Task 1 ZIP. In Colab upload a single `task2_inputs.zip` containing those two files at its root. The notebook selects the CNN checkpoint on validation and writes `task2_artifacts.zip`. The final comparison uses the sealed test split.
3. **03_redteam.ipynb** — Use `task2_artifacts.zip` and `results/task3/redteam_urls.csv`. The committed CSV is a synthetic practice set drafted with Codex. Its five false alarms and zero misses do not establish successful evasions or fulfil the separate student-authored requirement. Keep the input and scored rows from `task3_artifacts.zip` together in `results/task3/`.
4. **04_hdfs_rnn.ipynb** — Obtain [HDFS_v1.zip from Loghub](https://zenodo.org/records/8196385) and place the intact ZIP in `data/`. This notebook reads the three preprocessed tables and produces `task4_artifacts.zip`. Reuse its 20 sampled blocks in the original order.
5. **05_handover.ipynb** — Run from the project folder or `notebooks/` after preparing the files below. In a fresh Colab session upload the matching private `task5_inputs.zip`. The notebook calls the script twice, compares results to the reference scores and exports `task5_artifacts.zip`.

### Files for local handover

Copy the following members from the archives without renaming them. Keep each run's model and metadata together.

| Archive | Destination | Files |
|---|---|---|
| Task 1 | `models/` | `url_baseline.joblib`, `url_baseline.json` |
| Task 2 | `models/` | `cnn.pt`, `cnn_config.json` |
| Task 2 | `results/task2/` | `url_test.csv` |
| Task 3 | `results/task3/` | `redteam_urls.csv`, `redteam_scored.csv` |
| Task 4 | `models/` | `gru.pt`, `gru_config.json`, `count_baseline.joblib` |
| Task 4 | `results/task4/` | `hdfs_test.csv` |
| Task 4 | `examples/` | `hdfs_20.csv`, `hdfs_20_reference.csv` |

The URL baseline stores its fitted vectorizer and classifier. The count baseline uses the vocabulary and count threshold in `gru_config.json`. The handover script loads only neural weights. The five handover outputs belong under `results/task5/`. Never load an untrusted joblib file.

## Reading the results

The URL test split separates domains. New HDFS block IDs can still repeat event sequences, so the notebook reports both overall and unseen-sequence results. The 10 practice strings and 20 random blocks check prediction consistency. They do not estimate field performance. See notebook 05 for the conditional forecasts and the CISO brief.

Codex assisted with code, explanation, practice inputs and verification. Appendix B should document actual student contributions, commit hashes and AI use. Exclude original datasets, instructor cases and private handover packages from the public repository.
