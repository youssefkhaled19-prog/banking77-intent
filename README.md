# Banking77 Intent Detection — NLP Final Project (Idea 2)

Classify banking customer messages into 77 intents with three models on the same split:
TF-IDF + linear classifier, BiLSTM + GloVe, and a fine-tuned transformer (BERT on GPU, DistilBERT on CPU).
Metrics: accuracy and macro-F1. Includes error analysis, a zero-shot bonus experiment and a Gradio demo.

## Files

| File | Purpose |
|---|---|
| `banking77_intent.ipynb` | The whole project: EDA, preprocessing, 3 models, evaluation, error analysis, bonus |
| `app.py` | Gradio demo (run after the notebook) |
| `requirements.txt` | Python packages |
| `data/` | Train / val / test split saved as CSV (created by the notebook) |
| `outputs/` | Figures and tables for the report and slides (created by the notebook) |
| `models/` | Saved models (created by the notebook, not committed to git) |

## Setup in VS Code

1. Install **Python 3.11 or 3.12** and VS Code with the **Python** and **Jupyter** extensions.
2. Open this folder in VS Code (File → Open Folder), then open a terminal (Terminal → New Terminal).
3. Create and activate a virtual environment:

   Windows (PowerShell)
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   macOS / Linux
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```
4. **NVIDIA GPU only:** first install the CUDA build of PyTorch using the command from the selector at https://pytorch.org/get-started/locally/. Skip this step on CPU-only machines or Macs.
5. Install everything else:
   ```
   pip install -r requirements.txt
   ```
6. Open `banking77_intent.ipynb`, click **Select Kernel** (top right) → Python Environments → `.venv`, then **Run All**.

The first run downloads the dataset, GloVe vectors (~376 MB) and the transformer weights; later runs use the cache.

## Expected run time

| Step | GPU | CPU laptop |
|---|---|---|
| TF-IDF models | ~1–2 min | ~1–2 min |
| BiLSTM | ~1 min | ~3–8 min |
| Transformer (5 epochs) | ~5 min (BERT-base) | ~30–60 min (DistilBERT) |

The notebook picks BERT-base when it finds a CUDA GPU and DistilBERT otherwise; the choice is printed in the first cell and recorded in `outputs/summary.json`. To force one, edit `TRANSFORMER_NAME` in the setup cell.

## Demo

After the notebook finishes:
```
python app.py
```
Open the URL it prints (usually http://127.0.0.1:7860), type a message and see the top-5 intents with confidence.

## Where the report material comes from

| Report section | Files in `outputs/` |
|---|---|
| Data & EDA | `class_distribution.png`, `class_counts.csv`, `text_length.png`, `length_stats.csv`, `example_rows.csv` |
| Models | `tfidf_tuning.csv`, `training_curves.png`, `bilstm_history.csv`, `transformer_history.csv` |
| Results | `model_comparison.csv`, `model_comparison.png`, `per_class_scores_best.csv` |
| Confusion | `confusion_matrix_*.png`, `top_confused_pairs.csv` |
| Error analysis | `error_analysis_sample.csv` (read and correct the error types, fill in `notes`), `errors_all.csv` |
| Bonus | `model_comparison_with_bonus.csv` |
| All numbers in one place | `summary.json` |

## Troubleshooting

* **PowerShell refuses to activate the venv:** run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.
* **Out of memory on GPU:** lower `BATCH_SIZE` in the transformer cell to 16.
* **Training on CPU is too slow:** run only the transformer section on Google Colab with a GPU, or lower `EPOCHS` to 3 and mention it in the report.
