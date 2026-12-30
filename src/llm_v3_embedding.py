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


# ---------------- V3 MiniLM embeddings (offline attached dataset) ----------------
import os, time, glob as _glob
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["TRANSFORMERS_OFFLINE"]="1"
print("kaggle input tree:")
for p in sorted(_glob.glob("/kaggle/input/*")): print(" ", p)
cands = _glob.glob("/kaggle/input/**/all-MiniLM-L6-v2", recursive=True) + \
        _glob.glob("/kaggle/input/**/modules.json", recursive=True)
print("model candidates:", cands)
model_path = None
for c in cands:
    d = c if c.endswith("all-MiniLM-L6-v2") else os.path.dirname(c)
    if os.path.exists(os.path.join(d, "modules.json")) or os.path.exists(os.path.join(d,"config.json")):
        model_path = d; break
print("MODEL_PATH", model_path)
assert model_path, "MiniLM dataset not attached/found - attach ahmedhazemhassan/embedding"

import torch
print("cuda available:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
from sentence_transformers import SentenceTransformer
st = SentenceTransformer(model_path, device="cuda" if torch.cuda.is_available() else "cpu")
st.max_seq_length = 256
print("embedding dim:", st.get_sentence_embedding_dimension())

def texts_of(df):
    return (df["response_a"].map(parse_text).str.slice(0,2000).tolist(),
            df["response_b"].map(parse_text).str.slice(0,2000).tolist())
ta, tb = texts_of(train); tea, teb = texts_of(test)

# Pilot: 2,000 texts timing
pilot = (ta+tb)[:2000]
t0=time.time()
pe = st.encode(pilot, batch_size=256, normalize_embeddings=True,
               show_progress_bar=False, convert_to_numpy=True)
pilot_s = time.time()-t0
print(f"PILOT 2000 texts in {pilot_s:.1f}s, shape {pe.shape}, "
      f"est full {len(ta)+len(tb)} texts ~{pilot_s*(len(ta)+len(tb))/2000/60:.1f} min")

def encode_all(texts):
    return st.encode(texts, batch_size=256, normalize_embeddings=True,
                     show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
t0=time.time()
ea, eb = encode_all(ta), encode_all(tb)
tea_e, teb_e = encode_all(tea), encode_all(teb)
print(f"FULL embedding done in {(time.time()-t0)/60:.1f} min", ea.shape, eb.shape)
np.save("emb_a.npy", ea); np.save("emb_b.npy", eb)

def emb_feats(a,b):
    cos = np.sum(a*b, axis=1, keepdims=True)
    return np.hstack([a-b, cos]).astype(np.float32)
E, E_test = emb_feats(ea,eb), emb_feats(tea_e,teb_e)
X3 = np.hstack([X.astype(np.float32), E])
X3_test = np.hstack([X_test.astype(np.float32), E_test])
sign3 = np.concatenate([swap_sign, -np.ones(E.shape[1]-1), [1.0]])
print("V3 feature matrix", X3.shape, "NaN", np.isnan(X3).sum())
X, X_test, swap_sign = X3, X3_test, sign3

def make_models():
    models = {}
    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = LGBMClassifier(
            n_estimators=600, learning_rate=0.03, num_leaves=31,
            subsample=0.9, colsample_bytree=0.7, random_state=42, verbose=-1)
    except Exception as e:
        print("lightgbm unavailable:", e)
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(
            n_estimators=600, learning_rate=0.03, max_depth=5,
            subsample=0.9, colsample_bytree=0.7, tree_method="hist",
            random_state=42, eval_metric="mlogloss")
    except Exception as e:
        print("xgboost unavailable:", e)
    return models

groups = prompts.map(lambda t: hashlib.md5(t.encode()).hexdigest()).values
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
results, test_preds, swap_diffs = {}, {}, {}
for name in make_models():
    oof = np.zeros((len(y),3)); tp = np.zeros((len(test),3))
    fold_ll, swap_folds = [], []
    for fold_i,(tr_idx,va_idx) in enumerate(skf.split(X,y,groups=groups)):
        ov = len(set(groups[tr_idx]) & set(groups[va_idx]))
        print(f"{name} fold {fold_i} group overlap:", ov); assert ov==0
        X_tr = np.vstack([X[tr_idx], X[tr_idx]*swap_sign])
        y_swap = y[tr_idx].copy(); y_swap[y[tr_idx]==0]=1; y_swap[y[tr_idx]==1]=0
        y_tr = np.concatenate([y[tr_idx], y_swap])
        m = make_models()[name]; t0=time.time(); m.fit(X_tr,y_tr)
        oof[va_idx] = m.predict_proba(X[va_idx])
        p_swap = m.predict_proba(X[va_idx]*swap_sign)
        swap_folds.append(float(np.abs(p_swap-oof[va_idx][:,[1,0,2]]).mean()))
        tp += m.predict_proba(X_test)/5
        fold_ll.append(log_loss(y[va_idx], oof[va_idx], labels=[0,1,2]))
        print(f"{name} fold {fold_i} logloss {fold_ll[-1]:.5f} fit {(time.time()-t0)/60:.1f} min")
    ll = log_loss(y,oof,labels=[0,1,2]); acc = accuracy_score(y,oof.argmax(1))
    results[name] = {"oof_logloss":round(float(ll),5),"oof_accuracy":round(float(acc),5),
        "fold_logloss":[round(float(f),5) for f in fold_ll],
        "fold_std":round(float(np.std(fold_ll)),5),
        "vs_v2_grouped_1.02681":round(float(ll)-1.02681,5)}
    test_preds[name]=tp; swap_diffs[name]=round(float(np.mean(swap_folds)),5)
    print(name, results[name], "swap diff", swap_diffs[name])
best = min(results, key=lambda k: results[k]["oof_logloss"])
print("BEST_MODEL", best)
print("V2 grouped baseline 1.02681 / 47.35% | V2 public 1.02473 rank 348")
sub = pd.DataFrame(test_preds[best], columns=cols); sub.insert(0,"id",test["id"].values)
sub.to_csv("submission.csv", index=False); print("submission.csv", sub.shape)
print("SWAP_DIFFS_JSON", json.dumps(swap_diffs))
print("RESULTS_JSON", json.dumps(results))

# --- Pre-submit verification (added 30 Dec 2026 audit fix) ---
# Probability clipping + renormalization, then explicit format checks
_p = np.clip(sub[cols].values.astype(float), 1e-6, 1 - 1e-6)
_p = _p / _p.sum(axis=1, keepdims=True)
sub[cols] = _p
_sample = pd.read_csv(find_file("sample_submission.csv"))
_checks = {
    "columns_match": list(sub.columns) == list(_sample.columns),
    "shape_match": sub.shape == _sample.shape,
    "ids_order_match": bool((sub["id"].values == _sample["id"].values).all()) if len(sub) == len(_sample) else False,
    "probs_finite": bool(np.isfinite(sub[cols].values).all()),
    "probs_in_0_1": bool(((sub[cols].values >= 0) & (sub[cols].values <= 1)).all()),
    "rows_sum_to_1": bool(np.allclose(sub[cols].sum(axis=1), 1.0, atol=1e-6)),
}
for _k, _v in _checks.items():
    print(_k, "PASS" if _v else "FAIL")
assert all(_checks.values()), "VERIFICATION FAILED"
sub.to_csv("submission.csv", index=False)
print("ALL_CHECKS_PASS")
