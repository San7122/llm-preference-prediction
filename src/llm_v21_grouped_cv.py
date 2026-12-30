"""
LLM Classification Finetuning - V2 feature experiment (Sanjana Thakur)
Features: length, markdown, code blocks, refusal, formatting, prompt-response overlap.
Models: Logistic Regression, LightGBM, XGBoost (fallback HistGradientBoosting).
Validation: 5-fold Stratified CV, A/B swap augmentation inside training folds only.
No winner/model-name columns used as features (leakage guard).
"""
import json, re, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import hashlib
from sklearn.metrics import log_loss, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

REFUSALS = ["i cannot", "i can't", "i am unable", "i'm unable", "as an ai",
            "i apologize", "sorry, but", "i don't know", "i do not know",
            "cannot help", "can't help", "not able to"]
TOKEN = re.compile(r"[a-z0-9]+")

def find_file(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert hits, f"{name} not found under /kaggle/input"
    return hits[0]

def parse_text(x):
    """Responses/prompts may be JSON lists of strings or plain text."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = str(x)
    try:
        v = json.loads(s)
        if isinstance(v, list):
            return "\n".join(str(t) for t in v)
        if isinstance(v, str):
            return v
    except Exception:
        pass
    return s

def resp_features(text):
    t = text or ""
    low = t.lower()
    words = TOKEN.findall(low)
    n_words = len(words)
    lines = t.split("\n")
    return [
        len(t), n_words, len(lines),
        np.mean([len(w) for w in words]) if words else 0,
        t.count(".") + t.count("!") + t.count("?"),
        t.count("**"), t.count("*"), t.count("#"), t.count("```"),
        len(re.findall(r"(?m)^\s*[-*+]\s", t)),
        len(re.findall(r"(?m)^\s*\d+[.)]\s", t)),
        t.count("`"), t.count("http"), t.count("["),
        sum(c.isupper() for c in t) / max(len(t), 1),
        sum(c.isdigit() for c in t) / max(len(t), 1),
        sum(not c.isalnum() and not c.isspace() for c in t) / max(len(t), 1),
        t.count("!"), t.count("?"), t.count(":"),
        int(any(r in low for r in REFUSALS)),
        int(len(t.strip()) == 0),
        len(set(words)) / max(n_words, 1),
        np.mean([len(l) for l in lines]) if lines else 0,
    ]

def overlap(prompt, resp):
    p = set(TOKEN.findall((prompt or "").lower()))
    r = set(TOKEN.findall((resp or "").lower()))
    if not p or not r:
        return [0.0, 0.0]
    inter = len(p & r)
    return [inter / len(p | r), inter / max(len(p), 1)]

def build(df):
    prompts = df["prompt"].map(parse_text)
    ra = df["response_a"].map(parse_text)
    rb = df["response_b"].map(parse_text)
    fa = np.array([resp_features(t) for t in ra], dtype=float)
    fb = np.array([resp_features(t) for t in rb], dtype=float)
    oa = np.array([overlap(p, r) for p, r in zip(prompts, ra)], dtype=float)
    ob = np.array([overlap(p, r) for p, r in zip(prompts, rb)], dtype=float)
    # [diff, sum, overlap-diff] -> swap augmentation negates diff blocks only
    X = np.hstack([fa - fb, fa + fb, oa - ob])
    n_diff = fa.shape[1]
    swap_sign = np.ones(X.shape[1])
    swap_sign[:n_diff] = -1
    swap_sign[-2:] = -1
    return X, swap_sign, prompts

train = pd.read_csv(find_file("train.csv"))
test = pd.read_csv(find_file("test.csv"))
cols = ["winner_model_a", "winner_model_b", "winner_tie"]
y = train[cols].values.argmax(1)
print("train", train.shape, "test", test.shape)
print("class distribution", np.bincount(y) / len(y))

X, swap_sign, prompts = build(train)
X_test, _, _ = build(test)
print("feature matrix", X.shape, "NaN", np.isnan(X).sum(), "Inf", np.isinf(X).sum())
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

# Leakage / reliability checks
print("duplicate prompt+response rows:", int(train.duplicated(subset=["prompt", "response_a", "response_b"]).sum()))
print("unique prompts:", prompts.nunique(), "of", len(prompts))
print("features used: hand-crafted only; winner/model columns excluded")

def make_models():
    models = {
        "logreg": make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, C=1.0)),
    }
    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = LGBMClassifier(
            n_estimators=600, learning_rate=0.03, num_leaves=31,
            subsample=0.9, colsample_bytree=0.9, random_state=42, verbose=-1)
    except Exception as e:
        print("lightgbm unavailable:", e)
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(
            n_estimators=600, learning_rate=0.03, max_depth=5,
            subsample=0.9, colsample_bytree=0.9, tree_method="hist",
            random_state=42, eval_metric="mlogloss")
    except Exception as e:
        print("xgboost unavailable:", e)
        models["hist_gb"] = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, random_state=42)
    return models

groups = prompts.map(lambda t: hashlib.md5(t.encode()).hexdigest()).values
print("prompt groups:", len(set(groups)))
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
test_preds = {}
swap_diffs = {}
for name in make_models():
    oof = np.zeros((len(y), 3))
    tp = np.zeros((len(test), 3))
    fold_ll = []
    swap_diff_folds = []
    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X, y, groups=groups)):
        overlap_groups = len(set(groups[tr_idx]) & set(groups[va_idx]))
        print(f"fold {fold_i} group overlap train/val:", overlap_groups)
        assert overlap_groups == 0
        # A/B swap augmentation on training fold only (swap A<->B flips label 0<->1)
        X_tr = np.vstack([X[tr_idx], X[tr_idx] * swap_sign])
        y_swap = y[tr_idx].copy()
        y_swap[y[tr_idx] == 0] = 1
        y_swap[y[tr_idx] == 1] = 0
        y_tr = np.concatenate([y[tr_idx], y_swap])
        model = make_models()[name]
        model.fit(X_tr, y_tr)
        oof[va_idx] = model.predict_proba(X[va_idx])
        p_swap = model.predict_proba(X[va_idx] * swap_sign)
        p_expected_swap = oof[va_idx][:, [1, 0, 2]]
        swap_diff_folds.append(float(np.abs(p_swap - p_expected_swap).mean()))
        tp += model.predict_proba(X_test) / 5
        fold_ll.append(log_loss(y[va_idx], oof[va_idx], labels=[0, 1, 2]))
    ll = log_loss(y, oof, labels=[0, 1, 2])
    acc = accuracy_score(y, oof.argmax(1))
    results[name] = {"oof_logloss": round(float(ll), 5),
                     "oof_accuracy": round(float(acc), 5),
                     "fold_logloss": [round(float(f), 5) for f in fold_ll],
                     "fold_std": round(float(np.std(fold_ll)), 5)}
    test_preds[name] = tp
    swap_diffs[name] = round(float(np.mean(swap_diff_folds)), 5)
    print(name, "swap consistency mean abs diff (0=perfect):", swap_diffs[name])
    print(name, results[name])

best = min(results, key=lambda k: results[k]["oof_logloss"])
print("BEST_MODEL", best)
print("V1 validation logloss 1.0919 | V1 public LB 1.09847 | random 1.09861")
print("V2 best OOF logloss", results[best]["oof_logloss"])

# Calibration check on OOF (reliability bins, no tuning on OOF)
oof_best = None
# recompute best OOF quickly from stored? use test ensemble only for submission;
# calibration reported from fold logloss spread + probability ranges
print("test pred mean per class", test_preds[best].mean(axis=0).round(4))
print("test pred min/max", float(test_preds[best].min()), float(test_preds[best].max()))

sub = pd.DataFrame(test_preds[best], columns=cols)
sub.insert(0, "id", test["id"].values)
assert sub.shape[0] == len(test) and not sub[cols].isna().any().any()
sub.to_csv("submission.csv", index=False)
print("submission.csv written", sub.shape)
# Verify against sample_submission
try:
    sample = pd.read_csv(find_file("sample_submission.csv"))
    print("sample_submission shape", sample.shape, "columns", list(sample.columns))
    print("submission columns match sample:", list(sub.columns) == list(sample.columns))
    print("submission ids match sample ids:", bool((sub["id"].values == sample["id"].values).all()) if len(sub)==len(sample) else "length differs (visible test vs sample)")
    print("prob rows sum to 1:", bool(np.allclose(sub[cols].sum(axis=1), 1.0, atol=1e-6)))
    print("probs in [0,1]:", bool(((sub[cols] >= 0) & (sub[cols] <= 1)).all().all()))
except Exception as e:
    print("sample_submission check failed:", e)

# V3 sentence-embedding availability check (offline, no download)
try:
    import torch
    print("torch available, cuda:", torch.cuda.is_available())
except Exception as e:
    print("torch unavailable:", e)
try:
    from sentence_transformers import SentenceTransformer
    print("sentence_transformers installed, trying cached MiniLM (local only)...")
    _m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    print("V3 MiniLM cached model loaded OK - embedding pilot possible")
except Exception as e:
    print("V3 embedding model NOT available offline:", type(e).__name__, str(e)[:200])
    print("V3 next step: attach a public MiniLM model dataset to the notebook, then run embedding pilot")

print("GROUPED_CV vs RANDOM_CV: random stratified XGBoost was 1.02556 / 47.57%")
print("SWAP_DIFFS_JSON", json.dumps(swap_diffs))
print("RESULTS_JSON", json.dumps(results))
