# Rumour Detection on PHEME with BERT, RoBERTa and DistilBERT

<a href="https://faizarashid-ai.github.io/Evaluating-BERT-based-language-models-for-detecting-misinformation/"><img src="assets/page_preview.png" alt="Preview of the interactive project page. Click to open it." width="100%"></a>

**[Open the interactive project page](https://faizarashid-ai.github.io/Evaluating-BERT-based-language-models-for-detecting-misinformation/)** with the 3D results chart and a step-by-step view of how it works.


Fine-tuning and comparing three transformer models for rumour detection on Twitter, following the setup of:

> R. Anggrainingsih, G. M. Hassan and A. Datta, "Evaluating BERT-based language models for detecting misinformation", *Neural Computing and Applications*, 37, 9937 to 9968 (2025). [Paper](https://link.springer.com/article/10.1007/s00521-025-11101-z)

## Task and Data

**Task:** binary classification of source tweets as rumour or non-rumour

**Data:** [PHEME](https://figshare.com/articles/dataset/PHEME_dataset_for_Rumour_Detection_and_Veracity_Classification/6392078), 6,425 source tweets from breaking-news events, split 80/20 into training and validation sets

## Setup

| Setting | Value |
|---|---|
| Models | bert-base-cased, roberta-base, distilbert-base-uncased |
| Max sequence length | 128 |
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 2e-5, 500 warmup steps, weight decay 0.01 |
| Framework | Hugging Face Trainer |

## Results

Validation set (20% of PHEME):

| Model | Accuracy | F1 (rumour) |
|---|---|---|
| BERT | 85.29% | 0.783 |
| RoBERTa | 85.91% | 0.796 |
| DistilBERT | **86.61%** | **0.797** |

![Model comparison](assets/results.png)

All three models perform within about 1.3 points of each other. DistilBERT is slightly best while being the smallest and fastest, which agrees with the paper's conclusion that the differences between these BERT-based models are small.

## How to Run

1. Download `PHEME_veracity.tar` and update `TAR_PATH` in the notebook
2. Open `bert_rumour_detection.ipynb` in Google Colab with a GPU runtime and run all cells

```bash
pip install transformers torch scikit-learn pandas nltk tqdm matplotlib tabulate
```

Weights & Biases tracking is optional: set `report_to="wandb"` and uncomment `wandb.login()` to enable it.
