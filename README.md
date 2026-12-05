# Sentiment Analysis of Emoji-Fused Reviews (ML + BERT): Paper Implementation

Implementation of **A. Khan, D. Majumdar, B. Mondal, "Sentiment analysis of emoji fused reviews using machine learning and Bert", *Scientific Reports* 15:7538 (2025)** ([doi](https://doi.org/10.1038/s41598-025-92286-0)), with MLflow experiment tracking.

Assignment 2: MAI608/AIC530 Advanced Programming for Artificial Intelligence, COMSATS University Islamabad.

## Repository contents

| Path | What it is |
|---|---|
| `paper/Sentiment_analysis_of_emoji_fused.pdf` | The implemented paper |
| `notebook/variant_1_without_emojis.ipynb` | **Variant I**: emojis removed, no augmentation |
| `notebook/variant_2_builtin_dictionary_smote.ipynb` | **Variant II**: emojis replaced by in-built dictionary tag words, augmentation |
| `notebook/variant_3_emojixt_smote.ipynb` | **Variant III**: emojis replaced by EMOJIXT sentiment words, augmentation |
| `Data/archive (5)/Tweets.csv` | Twitter US Airline Sentiment dataset (Kaggle, crowdflower), paper ref. 27 |
| `Data/archive (6)/Emoji_Dict.p` | In-built emoji dictionary (Kaggle *emoji-dictionary-1*), paper ref. 36 |
| `Data/emojixt_approx.csv` | **My own approximation** of the paper's EMOJIXT dictionary (250 emojis to sentiment words). The real EMOJIXT is copyrighted and not public |
| `screenshots/` | MLflow UI screenshots |
| `requirements.txt` | Python dependencies |

Each variant notebook has the same structure: setup, dataset, emoji handling, preprocessing, shared training/evaluation/MLflow functions, ML experiments, BERT experiment, results table in the paper's Table 2 format, Model Registry, comparison with the paper, discussion and conclusion. Every step has a markdown explanation.

## Method (as in the paper)

- **Preprocessing:** digits, punctuation and special-symbol removal; NLTK tokenization; stop-word removal; lemmatization; stemming.
- **Features:** TF-IDF and Word2Vec (300-dim) for the ML models; the BERT tokenizer and embeddings for BERT.
- **ML models:** SVM, Logistic Regression, Random Forest, Multinomial NB, on both feature types (8 runs per variant).
- **BERT-base:** max length 80, batch 16, 10 epochs, lr 3e-5, Adam. The epoch with the best validation accuracy is used for testing (1 run per variant).
- **Splits:** ML 80:20, BERT 80:10:10, `random_state=42`.
- **Augmentation (Variants II and III):** SMOTE for the ML features. For BERT, random oversampling, because SMOTE cannot be applied to raw text.
- **Metrics:** accuracy, plus precision, recall and F1 per class (positive, negative, neutral).

Choices for details the paper does not specify (documented in the notebooks): lower-casing; lemmatize then stem; scikit-learn default hyperparameters (LR `max_iter=1000`); Word2Vec trained on the tweets (mean vector per tweet; MinMax-scaled for MNB only); `bert-base-uncased`.

## Two augmentation protocols (both were run)

The paper balances the data **before** splitting (its Fig. 2). This lets synthetic samples, which are built from tweets that later end up in the test set, leak into the training data. I ran the experiments with both orders:

| | Protocol A: **before the split** (paper's order) | Protocol B: **after the split** (leakage-free) |
|---|---|---|
| Order | SMOTE / oversampling, then split | Split first (stratified), then SMOTE / oversampling on the **training set only** |
| Test set | Contains synthetic samples and near-duplicates of training samples | Real tweets only, original class distribution (about 63% negative) |
| Split | Not stratified | Stratified |
| Status | First run, kept for comparison | **Current code in all notebooks** |

Variant I uses no augmentation, so for Variant I the two protocols differ only by the stratified split.

To reproduce Protocol A, change the code in these two places:

```python
# run_ml_experiments: replace the split / SMOTE lines with
X, y = extract(texts), labels.to_numpy(dtype=object)
if use_smote:
    X, y = SMOTE(random_state=SEED).fit_resample(X, y)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

# bert_split: replace the whole function with
def bert_split(texts, labels, oversample):
    X, y = texts.to_frame(), labels
    if oversample:
        X, y = RandomOverSampler(random_state=SEED).fit_resample(X, y)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X.iloc[:, 0], y, test_size=0.2, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=SEED)
    return (X_tr, y_tr), (X_va, y_va), (X_te, y_te)
```

## Results

All values are test accuracy in %. Each variant has 9 runs (4 ML models x 2 feature types + BERT), 27 runs in total per protocol.

### 1. Augmentation before the split (Protocol A, paper's order)

| Model | Features | Variant I | Variant II | Variant III |
|---|---|---|---|---|
| SVM | TF-IDF | 79.4 | 91.5 | 91.5 |
| LR | TF-IDF | 79.9 | 85.7 | 85.8 |
| RF | TF-IDF | 76.8 | 90.2 | 89.9 |
| MNB | TF-IDF | 70.1 | 83.8 | 83.8 |
| SVM | Word2Vec | 68.9 | 61.8 | 65.3 |
| LR | Word2Vec | 71.1 | 64.5 | 66.3 |
| RF | Word2Vec | 71.7 | 85.8 | 86.3 |
| MNB | Word2Vec | 65.0 | 51.4 | 54.6 |
| **BERT** | BERT embeddings | **84.5** | **92.1** | **91.3** |

### 2. Augmentation after the split (Protocol B, leakage-free)

| Model | Features | Variant I | Variant II | Variant III |
|---|---|---|---|---|
| SVM | TF-IDF | 78.1 | 78.5 | 78.5 |
| LR | TF-IDF | 78.8 | 77.0 | 77.0 |
| RF | TF-IDF | 75.5 | 76.1 | 76.2 |
| MNB | TF-IDF | 68.5 | 76.0 | 75.8 |
| SVM | Word2Vec | 66.8 | 58.8 | 61.8 |
| LR | Word2Vec | 70.3 | 62.8 | 65.2 |
| RF | Word2Vec | 70.8 | 68.1 | 69.8 |
| MNB | Word2Vec | 64.7 | 54.5 | 56.7 |
| **BERT** | BERT embeddings | **83.3** | **80.0** | **79.4** |

### 3. Comparison: paper vs before the split vs after the split

The paper's Table 2 does not say which feature set its ML rows use, so the ML rows below show TF-IDF (the best feature set in my runs). The Word2Vec rows are in the two tables above. Delta = after the split minus before the split, in percentage points.

**Variant I** (no augmentation)

| Model | Paper | Before split | After split | Delta |
|---|---|---|---|---|
| SVM | 72 | 79.4 | 78.1 | -1.3 |
| LR | 73 | 79.9 | 78.8 | -1.1 |
| RF | 73 | 76.8 | 75.5 | -1.3 |
| MNB | 67 | 70.1 | 68.5 | -1.6 |
| BERT | 85 | 84.5 | 83.3 | -1.2 |

**Variant II** (in-built emoji dictionary + augmentation)

| Model | Paper | Before split | After split | Delta |
|---|---|---|---|---|
| SVM | 74 | 91.5 | 78.5 | -13.0 |
| LR | 75 | 85.7 | 77.0 | -8.7 |
| RF | 85 | 90.2 | 76.1 | -14.1 |
| MNB | 81 | 83.8 | 76.0 | -7.8 |
| BERT | 91 | 92.1 | 80.0 | -12.1 |

**Variant III** (EMOJIXT approximation + augmentation)

| Model | Paper | Before split | After split | Delta |
|---|---|---|---|---|
| SVM | 74 | 91.5 | 78.5 | -13.0 |
| LR | 75 | 85.8 | 77.0 | -8.8 |
| RF | 85 | 89.9 | 76.2 | -13.7 |
| MNB | 80 | 83.8 | 75.8 | -8.0 |
| BERT | 92 | 91.3 | 79.4 | -11.9 |

### Key findings

- **Before the split, the paper's gains appear.** Variants II and III reach 83.8-92.1% for the best settings, close to or above the paper's numbers (BERT 92.1% / 91.3% vs the paper's 91% / 92%).
- **After the split, they disappear.** Variants II and III drop by 8 to 14 points and end up at the level of Variant I or below (BERT 80.0% / 79.4% vs 83.3% for Variant I). This is consistent with the paper's large Variant I to II/III gains coming mainly from leakage, not from the emoji handling.
- **Variant I is barely affected** (1.1 to 1.6 points lower), because it has no augmentation.
- **BERT is the best model in every variant under Protocol B**, and in Variants I and II under Protocol A, as in the paper. (Variant III under Protocol A is the only exception: SVM with TF-IDF is marginally higher, 91.5% vs 91.3%.)
- **TF-IDF beats Word2Vec** for every classifier. After the split, Word2Vec drops 2.7 to 10.2 points from Variant I to Variant II, while TF-IDF changes little (except MNB, +7.5). SMOTE interpolation between dense averaged vectors probably creates synthetic points that do not correspond to real tweets.
- **Variant II and III are almost identical** after the split (TF-IDF within 0.2 points), so the EMOJIXT approximation shows no measurable advantage over the in-built dictionary.
- **Emoji handling has a small effect:** only about 6% of the tweets contain emojis (794 in the paper, 821 detected here), and Variants II and III change the augmentation at the same time, so the two effects cannot be separated.
- **The paper has method problems and internal errors** (likely leakage, an impossible pipeline order, F1 values that contradict their own precision and recall). See the section "Findings and criticism of the paper" below.

Per-class precision, recall and F1 tables, the full discussion and the conclusion are in each variant notebook.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows cmd (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

1. **BERT on Google Colab (GPU).** Upload the project (`notebook/`, `Data/` and an empty `bert_outputs/`) to Google Drive as `MyDrive/Sentiment Analysis`. Open one variant notebook in Colab, set the runtime to T4 GPU, and choose *Run all*. Only the BERT cells train; the fine-tuned model and results are saved to `bert_outputs/Variant_I`, `Variant_II` or `Variant_III`. Repeat for each variant (about 30-60 minutes each). Errors in the final table cells on Colab can be ignored, because the ML runs are done locally.
2. **Locally.** Copy `bert_outputs/` from Drive into the project folder, open a variant notebook, and choose *Run all* (one notebook at a time). This trains the 8 ML runs, logs them and the BERT results to MLflow (9 runs), registers the best model and builds the comparison tables.

In the final runs the MLflow experiments were named `Emoji-Sentiment-Variant-I-v2`, `-II-v2` and `-III-v2` (set in cell 3 of each notebook) to keep them separate from the earlier before-the-split runs.

## MLflow UI

From the project folder (cmd):

```bash
cd /d "C:\path\to\project"
.venv\Scripts\activate
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Then open http://127.0.0.1:5001. Run it from the folder that contains `mlflow.db`, otherwise an old or empty database is shown.

`mlflow.db`, `mlruns/` and `bert_outputs/` are not committed because they are too large for GitHub; screenshots are in `screenshots/`.

## Findings and criticism of the paper

### Method problems

1. **Likely data leakage.** If SMOTE runs before the split, synthetic near-copies of training tweets end up in the test set, and the test set becomes balanced (about one third per class) instead of 63% negative. That makes the task easier and unrealistic. The paper's own Table 2 shows this pattern: negative recall drops from Variant I to Variant II (SVM 0.95 to 0.78, LR 0.94 to 0.75) while positive and neutral recall jump. **My own experiment supports this:** with augmentation before the split, Variants II and III reach 83.8-92.1% for the best settings; with augmentation after the split (training set only), the same models drop by 8 to 14 points (see Results 3).
2. **The pipeline cannot work as drawn.** Every figure puts augmentation before feature extraction, but SMOTE needs numeric features. Figs. 2 and 5 and the Variant II text also give three different orders (Fig. 2: preprocessing, augmentation, emoji replacement; Fig. 5: emoji replacement, preprocessing, augmentation; Variant II text: emoji replacement, SMOTE, then preprocessing).
3. **Emojis are too rare to explain the gain.** Only about 5-6% of tweets contain an emoji or emoticon (794 of 14,460), so a 6-14 point jump is not believable. Variants II and III score almost the same, so the custom EMOJIXT dictionary adds very little. My results agree: after the split, Variants II and III differ by at most 0.2 points with TF-IDF.
4. **It cannot be reproduced.** EMOJIXT is not available. The SVM kernel, the Word2Vec settings (CBOW or skip-gram, pre-trained or trained on the tweets) and which features each Table 2 row used are not given.
5. **The evaluation is weak.** One split, one run, no cross-validation, no statistical tests, one domain (airlines only, which the authors admit).
6. **Table 3 is not a fair comparison.** The earlier works were tested on the real, imbalanced data; the paper's numbers probably come from a balanced and leaked test set. That is where the "9% better" claim (92% vs 83%) comes from.
7. **SMOTE is misdescribed.** The paper says augmentation is used "to get rid of overfitting". SMOTE balances classes; it does not reduce overfitting.

### Errors inside the paper

- The tweet count is given as 14,640 and also as "14,460" (p. 9).
- The text says MNB scored 80% in Variant II and 81% in Variant III; Table 2 says 81% and 80%.
- Some F1 values do not match their own precision and recall (F1 = 2PR/(P+R)):

| Row | Class | Precision | Recall | F1 computed | F1 in paper |
|---|---|---|---|---|---|
| RF, Variant I | Positive | 0.69 | 0.76 | 0.72 | 0.60 |
| RF, Variant I | Negative | 0.61 | 0.91 | 0.73 | 0.83 |
| MNB, Variant III | Negative | 0.72 | 0.85 | 0.78 | 0.85 |
| MNB, Variant III | Neutral | 0.83 | 0.68 | 0.75 | 0.78 |

- The BERT algorithm and hyperparameters are cross-referenced to the "Word2Vec" section (twice), which is the wrong section.
- "Classification" is listed as an evaluation metric (p. 9); accuracy is probably meant.
- The BERT loss curves (Figs. 7 and 8) stay between about 0.62 and 0.76 while accuracy is above 90%, which is unusual for cross-entropy loss.
- Fig. 1 spells "thumps_up" instead of "thumbs_up" (minor).

## Notes and limitations

- The EMOJIXT dictionary used for Variant III is my own approximation, so Variant III cannot match the paper exactly.
- The paper does not give ML hyperparameters, the SVM kernel, Word2Vec settings, the random seed or the split details; the values used here are listed above.
- Results of Protocol A come from the first runs of the project and are kept for comparison; Protocol B is the code that is in the notebooks now.
