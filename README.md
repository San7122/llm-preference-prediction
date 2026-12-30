# LLM Preference Prediction — Kaggle Case Study

**Predicting which of two chatbot responses a human preferred (A wins / B wins / tie)** in the Kaggle *LLM Classification Finetuning* competition, scored by multiclass log loss (lower is better; random guessing = 1.0986).

**Author:** Sanjana Thakur — solo AI/ML Engineer (LLM, RAG, LangGraph)
[Kaggle](https://www.kaggle.com/loksan) · [LinkedIn](https://www.linkedin.com/in/sanjana-thakur-sunzoo/) · [GitHub](https://github.com/San7122) · [varaai.org](https://varaai.org)

> **Reading the numbers:** *OOF* = out-of-fold cross-validation on training data. *Public* = actual Kaggle public leaderboard score from a real submission. They are always reported separately.

## Results (verified)

| Version | Approach | OOF / validation log loss | Accuracy | Public log loss | Public rank |
|---|---|---|---|---|---|---|
| V1 | TF-IDF difference + Logistic Regression | 1.0919 (hold-out) | 42.01% | 1.09847 | 487 |
| V2 | 50 hand-crafted features + XGBoost | 1.02681 (grouped OOF) | 47.35% | 1.02473 | 348 |
| V3 | V2 + MiniLM embedding diff/cosine (435 features) + XGBoost | 1.02250 (grouped OOF) | 47.58% | **1.02316** | **341 / 519** |

The V1→V2 jump (public −0.07374) came from feature engineering; V2→V3 (grouped OOF −0.00431, public −0.00157) was a smaller, genuine step from semantic embeddings. No score here is estimated or projected — every number was measured.

## Problem
57,477 labelled battles: a prompt, two anonymous responses, and a human preference label. The challenge is that preference depends on form (length, structure, refusals) as much as content, ties are inherently noisy, and repeated prompts make naive validation leak.

## Approach evolution
1. **V1 — TF-IDF baseline.** Word-identity difference features + Logistic Regression. Public 1.09847, barely above random. Lesson: *which* words appear is a weak signal; *how* a response is written matters more.
2. **V2 — Hand-crafted features + XGBoost.** 50 features per battle: length, markdown structure, code blocks, refusal phrases, formatting ratios, lexical diversity, prompt–response overlap — encoded as A−B difference, A+B sum and overlap difference so A/B swap augmentation is exact. Public 1.02473.
3. **V3 — + MiniLM embeddings.** Frozen all-MiniLM-L6-v2 embeddings (384-dim) per response; embedding difference + cosine similarity concatenated with V2 features (435 total), same XGBoost and same validation. Public 1.02316, rank 341/519.

## Validation discipline
- **Prompt-grouped CV:** 5-fold StratifiedGroupKFold by prompt hash — a repeated prompt can never sit in both train and validation. Group overlap asserted and verified as **0 in every fold**.
- **Swap augmentation inside training folds only;** validation rows untouched.
- **Swap consistency measured:** predicting a swapped battle should return swapped probabilities (mean abs diff, 0 = perfect): V2 0.00783, V3 0.01283.
- **No leakage paths:** winner/model-name columns never used as features; all preprocessing per-row; embeddings from a frozen pretrained model, never fitted on labels.
- **Submission format verified** against `sample_submission.csv` (columns, ids/order, shape, finite probabilities in [0,1], rows sum to 1) with probability clipping and renormalisation before submitting.

## Reproducibility
- Code in `src/` (V2 grouped-CV experiment, V3 embedding experiment), fixed seed 42.
- Runs on Kaggle with internet disabled (competition rule), GPU ≤ 9 hours; MiniLM attached as a versioned model input.
- `submission.csv` columns: `id, winner_model_a, winner_model_b, winner_tie`.
- Competition data is not redistributed in this repo.

## Limitations (honest)
- ~47.6% accuracy on a 3-class human-preference task; much of the remaining error is inherent label noise, especially the tie class.
- Responses are truncated before embedding; very long responses lose tail signal.
- The prompt is not embedded — prompt–response relevance uses token overlap only.
- Surface features cannot judge factual correctness; a long wrong answer can outscore a short right one.
- Grouped CV blocks identical-prompt leakage, not near-duplicate prompts.

## Next steps
DeBERTa / small open-LLM classification head with LoRA, longer embedding context, prompt embedding features, calibration fitted inside CV — each judged by the same grouped CV before submission. No future improvement is guaranteed.

## Credits & license
- Embeddings: **all-MiniLM-L6-v2** (sentence-transformers), **Apache License 2.0**, via Kaggle dataset `ahmedhazemhassan/embedding` and versioned Kaggle Model `srg9000/all-minilm-l6-v2`. Competition rules allow freely/publicly available external data including pretrained models.
- Competition data belongs to Kaggle / the competition hosts and is not redistributed here.
- All modelling code in this repository is original work by the author.
