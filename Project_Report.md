# Mini Project: Insurance Claim Prediction + M&A RAG Assistant

Files in this folder:
- `partA_insurance_claim.py`: Part A (ML). Writes charts and metrics to `outputs_partA/`.
- `partB_mna_rag.py`: Part B (LangChain + FAISS RAG). Saves the index to `faiss_index_mna/`.
- `outputs_partA/`: EDA charts, confusion matrices, ROC curves, `model_comparison.csv`, `test_predictions.csv`.

Install: `pip install pandas scikit-learn matplotlib seaborn langchain langchain-community langchain-openai langchain-text-splitters langchain-huggingface faiss-cpu pypdf`

---

## Part A: Insurance Claim Prediction (30%)

### Task 1. Dataset understanding
- Shape: **1,338 rows × 8 columns**. Columns: `age, sex, bmi, children, smoker, region, charges, insuranceclaim`.
- Data types: all numeric. `bmi` and `charges` are float; the rest are integer.
- Missing values: **none**. There is **1 exact duplicate row**; it was kept because it may be a genuine second record.

### Questions
1. **Numerical variables:** `age`, `bmi`, `children` (a count), `charges`.
2. **Categorical variables:** `sex` (0/1), `smoker` (0/1), `region` (codes 0–3). They are stored as integers, so they are treated as categories. `region` is one-hot encoded because its codes have no order.
3. **Target variable:** `insuranceclaim` (1 = claim, 0 = no claim).
4. **Balance:** Moderately imbalanced. 783 claims (58.5%) vs 555 non-claims (41.5%). This is not severe, so accuracy is reported alongside precision, recall, F1 and ROC-AUC. The train/test split is stratified.

### Task 2. EDA
- Univariate charts: age, BMI, charges (right-skewed) and the claim count. See `outputs_partA/eda_univariate.png`.
- Bivariate checks: `eda_bivariate.png` and `eda_correlation.png`.
- Notable findings:
  - Mean charges are about **16,424 for claimants vs 8,821 for non-claimants**.
  - Correlation with the target: `children` −0.41, `bmi` +0.38, `smoker` +0.33, `charges` +0.31, `age` +0.11. `sex` and `region` are close to zero.

### Task 3. Preprocessing
- Features and target are separated. The split is **80/20 stratified** (1,070 train, 268 test), with `random_state=42`.
- Numeric features (`age`, `bmi`, `children`, `charges`): median imputation (no missing values here, but kept for robustness), then standard scaling for Logistic Regression.
- `sex`, `smoker`: passed through as 0/1.
- `region`: one-hot encoded, dropping the first category.
- **Leakage prevention:** every transformation sits inside a scikit-learn `Pipeline`. During cross-validation and final fitting, the scaler and encoder learn only from training data.

**Why transformations should be learned from the training set only:** A scaler or encoder stores statistics such as the mean and standard deviation. If these are computed on the full dataset, information from the test rows enters training. For example, the `charges` mean is 13,023 on the training set but 13,270 on the full data. That makes test performance look better than it would on truly unseen data. The test set must stand in for future, unseen customers, so any parameter that comes from it defeats that purpose.

### Task 4. Models
Both models were trained on the training set only. Predictions and probabilities were generated on the test set. Cross-validation used 5 stratified folds on the training set.

| Model | CV accuracy | CV ROC-AUC | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression (scaled) | 0.882 | 0.926 | 0.858 | 0.879 | 0.879 | 0.879 | 0.903 |
| Random Forest (300 trees) | 0.953 | 0.992 | **0.966** | **0.963** | **0.981** | **0.972** | **0.993** |

Random Forest is the stronger model. It also has the best recall on claimants (0.98 vs 0.88), which matters for the false-negative discussion below.

**Caveat to check before relying on these numbers:** `charges` is a feature, and it is strongly linked to claims. If claims are recorded as a result of charges, the model partly learns the answer from the input. Confirm with the data owner how `insuranceclaim` is defined. Dropping `charges` and re-running is a useful sensitivity test. The script does not do this automatically.

### Part A discussion questions
1. **Target variable:** `insuranceclaim` (claim vs no claim).
2. **Metrics:** Recall and precision for the positive class, F1, ROC-AUC (ranking quality across thresholds), and the confusion matrix. Accuracy is secondary because the classes are not perfectly balanced.
3. **Why false negatives matter:** A false negative is a customer who will claim but is predicted not to. The insurer may under-reserve capital, price the policy too cheaply, or miss a case that needs early review. In a health-related setting, a missed high-risk person may not get preventive care.
4. **Explaining to a healthcare professional:** The model gives a probability, not a diagnosis. It combines factors such as age, BMI, smoking status and past charges, based on patterns in past policies. It identifies people who look similar to past claimants. A clinician should treat it as a screening aid and check individual cases. Its outputs must not replace clinical judgement.
5. **Deployment risks:**
   - Data age and representativeness. Does the sample match the current customer base?
   - Target definition. Confirm `insuranceclaim` and its dependence on `charges`.
   - Fairness. `sex` and `region` could lead to unfair pricing or treatment. Test subgroup performance.
   - Calibration and drift. Probabilities need recalibration, and performance must be monitored over time.
   - Privacy and governance. Personal data needs protection and a documented, approved use.
   - Regulation. Decisions that affect pricing or cover may need explainability and audit.

---

## Part B: LangChain + RAG M&A Knowledge Assistant (70%)

The knowledge source is **only** `M&A_Due_Diligence_Playbook.pdf`. The pipeline uses no internet search, no other documents and no outside knowledge.

### Task 1. Load, process and chunk
- Loader: `PyPDFLoader` (2 pages extracted).
- Splitter: `RecursiveCharacterTextSplitter`, which splits on paragraphs, then lines, then sentences.
- Experiment on 10 labelled questions. Score = share of questions where a top-4 chunk contains the expected keyword.

| Chunk size | Overlap | Chunks | Hit rate@4 |
|---|---|---|---|
| 200 | 20 | 22 | 90% |
| 400 | 50 | 12 | 90% |
| **800** | **100** | **6** | **100%** |
| 1500 | 200 | 3 | 100% |

**Selected: 800 / 100.** Both 800 and 1500 scored 100%, so I chose the smaller one to limit noise sent to the LLM.

**Limitation:** The playbook is only two pages. At 800 characters it becomes six chunks, so top-4 retrieval covers two-thirds of the document. This experiment is therefore weak evidence. A longer document would make the choice matter more.

Also note that the PDF contains encoding artefacts (e.g. `■` in place of hyphens, and `M&A;`). These can affect keyword matching and answer quality.

### Questions
1. **Why chunking is needed:** Embedding models and LLMs have limited input size. Smaller pieces let retrieval match the specific part of a document that answers a question, instead of a whole document.
2. **Chunks too small:** Definitions get separated from their explanations, and each chunk has too little context to match a query. More chunks must be retrieved to cover one topic. The 200-character test scored lowest (90%).
3. **Chunks too large:** Each chunk mixes several topics, so it matches queries weakly. More irrelevant text goes to the LLM, which costs more and can dilute the answer.
4. **How the chunk size was chosen:** The experiment above, with ties broken toward the smaller size, and the limitation noted.

### Task 2. Embeddings
1. **What an embedding is:** A list of numbers (a vector) that represents the meaning of a piece of text. Texts with similar meaning get vectors that point in similar directions.
2. **Why RAG needs them:** They let the system find the chunks most relevant to a question by meaning, not only by exact words.
3. **Semantic similarity:** The question and each chunk are converted to vectors. Cosine similarity measures the angle between them. The chunks with the highest similarity are retrieved and passed to the LLM.

**Embedding model used:**
- With `OPENAI_API_KEY` set: OpenAI `text-embedding-3-small`.
- Without a key: an offline TF-IDF + LSA fallback, fitted on the playbook chunks. It needs no internet access but is weaker than a neural model, since it captures word overlap more than meaning.

I could not use a local sentence-transformers model in testing because the Hugging Face download was blocked on this machine.

### Task 3. Vector store
- FAISS index built from the 6 playbook chunks only and saved to `faiss_index_mna/`. Nothing else is added to it.

### Task 4. RAG pipeline
Flow: question → FAISS retriever (top-4) → prompt with the retrieved context → `ChatOpenAI` (`gpt-4o-mini`, temperature 0) → answer. The answer shows the page numbers of the sources, and the script prints the retrieved passages.

### Task 5. Prompt engineering
The system prompt instructs the model to:
- use only the retrieved context;
- say exactly "The information is not available in the M&A Playbook." when the answer is missing, instead of guessing;
- give concise answers with short bullets, citing pages such as (p.2);
- state when the context only partly answers a question.

**Discussion questions (Part B):** The brief's Task 5 questions (target variable, metrics, false negatives, healthcare explanation, deployment risks) belong to the ML part. They are answered in Part A above.

---

## What was verified and what was not

**Verified by running:**
- Part A end to end: data checks, EDA charts, preprocessing, both models, test metrics. All numbers above come from this run.
- Part B: PDF loading, chunking, the chunk-size experiment, FAISS index build, and retrieval of the top-4 passages.

**Not verified:**
- **Answer generation with the LLM.** There is no OpenAI key on this machine, so the generation step has not been run. The grounding prompt and the refusal behaviour (e.g. a question such as "capital of France") are unverified. Set `OPENAI_API_KEY` and run `python partB_mna_rag.py --ask "What is EV/EBITDA?"` to test it.
- **Sentence-transformers embeddings.** Not tested, because the model download is blocked here.

**Two things to confirm with your instructor or data owner:** the definition of `insuranceclaim` (see the `charges` caveat), and whether the offline fallback is acceptable for submission or whether the OpenAI embeddings should be used.
