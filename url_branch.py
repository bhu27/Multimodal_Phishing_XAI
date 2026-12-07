#!/usr/bin/env python3
"""
URL branch of the phishing detector:
clean -> features -> split -> train -> eval -> explain -> external, plus single-URL prediction.

Usage:
    python url_branch.py all                    # clean .. eval, explain (+ external if the file exists)
    python url_branch.py train                  # run a single stage
    python url_branch.py eval explain external  # run several stages in order
    python url_branch.py all --base-dir D:\\mini

    python url_branch.py explain                # global SHAP plots + plain-English summary
    python url_branch.py predict                # interactive: type a URL, get verdict + reasons
    python url_branch.py predict --url "http://paypal-secure-login.xyz/verify?id=1" --plot

Needs:  pip install shap
"""
import matplotlib
matplotlib.use("Agg")
import argparse
import ipaddress
import json
import math
import re
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import joblib
import numpy as np
import pandas as pd
import tldextract
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)

DEFAULT_BASE = Path(__file__).resolve().parent
TARGET = "is_malicious"          # 1 = malicious, 0 = legitimate
SEED = 42
DATA_FOLDER = "url_dataset"       # folder under the base dir that holds the datasets
EXTERNAL_EXTRACTOR = "notebook"   # set by --external-extractor

# ----------------------------------------------------------------------------- features
# Keep these lists identical to url_feature_extraction(2).ipynb.
SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "verification", "account", "secure",
    "update", "password", "banking", "confirm", "wallet", "recover",
    "authenticate", "support", "webscr", "credential", "suspend", "unlock",
]
BRAND_WORDS = [
    "paypal", "google", "facebook", "instagram", "microsoft", "apple",
    "amazon", "netflix", "linkedin", "whatsapp", "telegram", "metamask",
    "binance", "coinbase", "outlook", "icloud",
]
COMMON_TLDS = {"com", "org", "net", "edu", "gov", "in", "uk"}
BAD_EXT = re.compile(r"\.(exe|zip|rar|scr|bat|apk|js|sh|ps1)(?:$|[?#])")

_tld = tldextract.TLDExtract(suffix_list_urls=())   # offline suffix list


def normalize(url):
    """Strip scheme and leading www so the same site always looks the same."""
    url = re.sub(r"^[a-zA-Z]+://", "", str(url).strip())
    return re.sub(r"^www\d*\.", "", url, flags=re.I)


def hostname(url):
    try:
        return (urlsplit("//" + normalize(url)).hostname or "").lower()
    except ValueError:
        return ""


def registered_domain(url):
    ext = _tld(hostname(url))
    return f"{ext.domain}.{ext.suffix}" if ext.domain and ext.suffix else hostname(url)


def entropy(text):
    if not text:
        return 0.0
    n = len(text)
    return -sum((text.count(c) / n) * math.log2(text.count(c) / n) for c in set(text))


def extract_features(url):
    url = normalize(url)
    low = url.lower()
    try:
        p = urlsplit("//" + url)
        host, path, query, frag = (p.hostname or "").lower(), p.path, p.query, p.fragment
    except ValueError:
        host = path = query = frag = ""
    try:
        ipaddress.ip_address(host)
        has_ip = 1
    except ValueError:
        has_ip = 0
    ext = _tld(host)
    digits = sum(c.isdigit() for c in url)

    return {
        "url_length": len(url), "hostname_length": len(host), "path_length": len(path),
        "query_length": len(query), "fragment_length": len(frag),
        "path_depth": len([s for s in path.split("/") if s]),
        "dot_count": url.count("."), "digit_count": digits,
        "digit_ratio": digits / len(url) if url else 0,
        "special_char_count": sum(not c.isalnum() for c in url),
        "percent_encoded_count": len(re.findall(r"%[0-9a-fA-F]{2}", url)),
        "token_count": len(re.findall(r"[a-zA-Z0-9]+", url)),
        "url_entropy": entropy(url), "hostname_entropy": entropy(host),
        "path_entropy": entropy(path.lower()),
        "has_ip": has_ip, "has_at_symbol": int("@" in url),
        "has_double_slash_in_path": int("//" in path), "has_punycode": int("xn--" in host),
        "hostname_hyphen_count": host.count("-"),
        "hostname_digit_count": sum(c.isdigit() for c in host),
        "subdomain_count": len(ext.subdomain.split(".")) if ext.subdomain else 0,
        "tld_length": len(ext.suffix), "tld_is_common": int(ext.suffix.lower() in COMMON_TLDS),
        "domain_length": len(ext.domain),
        "has_query": int(bool(query)),
        "query_param_count": len(parse_qsl(query, keep_blank_values=True)),
        "has_fragment": int(bool(frag)),
        "has_bad_extension": int(bool(BAD_EXT.search(low))),
        # Match the notebook: count keyword occurrences across the full normalized URL.
        "suspicious_keyword_count": sum(low.count(w) for w in SUSPICIOUS_WORDS),
        "brand_keyword_count": sum(low.count(w) for w in BRAND_WORDS),
    }


def build_features(urls):
    return pd.DataFrame([extract_features(u) for u in urls])


# --- External-test extractor, copied from Untitled.ipynb (differs from the training one) ---
EXT_SUSPICIOUS = ["login", "verify", "account", "secure", "update", "bank", "confirm",
                  "password", "signin", "paypal", "support", "free", "bonus", "wallet", "auth"]
EXT_BRANDS = ["paypal", "google", "apple", "amazon", "microsoft", "facebook", "instagram",
              "netflix", "whatsapp", "bank", "telegram", "outlook"]
EXT_COMMON_TLDS = {"com", "org", "net", "edu", "gov", "mil", "int", "in", "uk", "us", "ca",
                   "au", "de", "fr", "jp", "io", "co", "info", "biz"}
EXT_BAD_EXT = {".exe", ".scr", ".zip", ".rar", ".apk", ".php"}


def entropy_ext(text):
    if not text:
        return 0
    probs = [text.count(ch) / len(text) for ch in set(text)]
    return -sum(q * math.log2(q) for q in probs)


def extract_features_external(url):
    url = str(url).strip()
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    parsed, extracted = urlsplit(url), _tld(url)
    host, path = parsed.hostname or "", parsed.path or ""
    query, frag = parsed.query or "", parsed.fragment or ""
    domain, subdomain, suffix = extracted.domain or "", extracted.subdomain or "", extracted.suffix or ""
    try:
        ipaddress.ip_address(host)
        has_ip = 1
    except ValueError:
        has_ip = 0
    tokens = re.split(r"[\W_]+", url.lower())
    return {
        "url_length": len(url), "hostname_length": len(host), "path_length": len(path),
        "query_length": len(query), "fragment_length": len(frag),
        "path_depth": len([x for x in path.split("/") if x]),
        "dot_count": url.count("."), "digit_count": sum(c.isdigit() for c in url),
        "digit_ratio": sum(c.isdigit() for c in url) / max(len(url), 1),
        "special_char_count": sum(not c.isalnum() for c in url),
        "percent_encoded_count": url.count("%"),
        "token_count": len([t for t in tokens if t]),
        "url_entropy": entropy_ext(url), "hostname_entropy": entropy_ext(host),
        "path_entropy": entropy_ext(path),
        "has_ip": has_ip, "has_at_symbol": int("@" in url),
        "has_double_slash_in_path": int("//" in path), "has_punycode": int("xn--" in host),
        "hostname_hyphen_count": host.count("-"),
        "hostname_digit_count": sum(c.isdigit() for c in host),
        "subdomain_count": len([x for x in subdomain.split(".") if x]),
        "tld_length": len(suffix), "tld_is_common": int(suffix.lower() in EXT_COMMON_TLDS),
        "domain_length": len(domain), "has_query": int(bool(query)),
        "query_param_count": len(query.split("&")) if query else 0,
        "has_fragment": int(bool(frag)),
        "has_bad_extension": int(any(path.lower().endswith(e) for e in EXT_BAD_EXT)),
        "suspicious_keyword_count": sum(w in url.lower() for w in EXT_SUSPICIOUS),
        "brand_keyword_count": sum(w in url.lower() for w in EXT_BRANDS),
    }


# ----------------------------------------------------------------------------- paths
class Paths:
    def __init__(self, base, raw=None, external=None):
        base = Path(base)
        self.base = base

        self.raw = Path(raw) if raw else base / DATA_FOLDER / "url_features_extracted1.csv"
        self.external = Path(external) if external else base / DATA_FOLDER / "external" / "phishbench.csv"

        d = base / DATA_FOLDER / "processed"

        self.cleaned = d / "cleaned_url_dataset.csv"
        self.features = d / "url_feature_dataset.csv"
        self.train = d / "train_dataset.csv"
        self.test = d / "test_dataset.csv"

        # URL models folder
        self.models = base / "models" / "url"

        # URL results folder
        self.results = base / "results" / "url"

        self.urls = []
        self.plot = False
        self.threshold = 0.5
        self.top = 4

        # Automatically create required directories
        for folder in (d, self.models, self.results):
            folder.mkdir(parents=True, exist_ok=True)

    def model_file(self, name):
        return self.models / f"{name.lower().replace(' ', '_')}_url_model.pkl"

    @property
    def feature_list(self):
        return self.models / "url_features.json"

    @property
    def best_model(self):
        return self.models / "best_url_model.pkl"

    @property
    def best_name(self):
        return self.models / "best_url_model.json"
# ----------------------------------------------------------------------------- stages
def clean(p):
    """Drop bad rows, normalise, remove conflicting/duplicate URLs, flip label to is_malicious."""
    df = pd.read_csv(p.raw, usecols=["URL", "ClassLabel"]).dropna()
    df = df[df["ClassLabel"].isin([0, 1])].astype({"ClassLabel": int})
    df["URL"] = df["URL"].astype(str).str.strip()
    df = df[df["URL"].str.contains(".", regex=False)]            # junk entries

    df["key"] = df["URL"].map(normalize).str.lower()
    df = df[df.groupby("key")["ClassLabel"].transform("nunique") == 1]   # conflicting labels
    df = df.drop_duplicates("key").drop(columns="key").reset_index(drop=True)

    df[TARGET] = (df["ClassLabel"] == 0).astype(int)             # raw: 0 = malicious
    df.to_csv(p.cleaned, index=False)
    print(f"[clean] {len(df)} rows -> {p.cleaned}")
    print(df[TARGET].value_counts(normalize=True).mul(100).round(2).to_string())


def features(p):
    df = pd.read_csv(p.cleaned)
    out = pd.concat([df, build_features(df["URL"])], axis=1)
    out.to_csv(p.features, index=False)
    print(f"[features] {out.shape} -> {p.features}")


def split(p):
    """80/20 split grouped by registered domain, so no domain appears in both sets."""
    from sklearn.model_selection import GroupShuffleSplit
    df = pd.read_csv(p.features)
    df["domain_group"] = df["URL"].map(registered_domain)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                  .split(df, groups=df["domain_group"]))
    train, test = df.iloc[tr], df.iloc[te]
    assert not set(train["domain_group"]) & set(test["domain_group"]), "Domain leakage!"
    train.to_csv(p.train, index=False)
    test.to_csv(p.test, index=False)
    print(f"[split] train={train.shape} test={test.shape}, no domain overlap")


def get_models():
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced",
                                         random_state=SEED))]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_split=2, min_samples_leaf=1,
            class_weight="balanced", random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.1, max_depth=-1, num_leaves=31, class_weight="balanced",
            random_state=SEED, n_jobs=-1, verbosity=-1),
    }


def train(p):
    df = pd.read_csv(p.train)
    cols = [c for c in df.columns if c not in ("URL", "ClassLabel", "domain_group", TARGET)]
    p.feature_list.write_text(json.dumps(cols, indent=2))
    for name, model in get_models().items():
        t0 = time.perf_counter()
        model.fit(df[cols], df[TARGET])
        joblib.dump(model, p.model_file(name))
        print(f"[train] {name}: {time.perf_counter() - t0:.1f}s -> {p.model_file(name).name}")


def scores(y, pred, prob):
    return {"Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1 Score": f1_score(y, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y, prob),
            "PR-AUC": average_precision_score(y, prob)}


def plot_confusions(y, preds, path, title):
    import matplotlib.pyplot as plt
    import seaborn as sns
    if len(preds) > 1:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
    else:
        fig, ax1 = plt.subplots(figsize=(6, 5))
        axes = [ax1]
    for ax, (name, pred) in zip(axes, preds.items()):
        sns.heatmap(confusion_matrix(y, pred), annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Legitimate", "Malicious"],
                    yticklabels=["Legitimate", "Malicious"])
        ax.set(title=name if len(preds) > 1 else title, xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(p):
    """Score all four models on the held-out test set; keep the one with the best recall."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    test = pd.read_csv(p.test)
    cols = json.loads(p.feature_list.read_text())
    X, y = test[cols], test[TARGET]

    rows, preds, models = [], {}, {}
    for name in get_models():
        models[name] = joblib.load(p.model_file(name))
        preds[name] = models[name].predict(X)
        prob = models[name].predict_proba(X)[:, 1]
        rows.append({"Model": name, **scores(y, preds[name], prob)})
        print(f"\n{name}\n" + classification_report(
            y, preds[name], target_names=["Legitimate", "Malicious"], digits=4))

    res = pd.DataFrame(rows).sort_values("Recall", ascending=False).reset_index(drop=True)
    print(res.round(4).to_string(index=False))
    res.to_csv(p.results / "model_comparison.csv", index=False)

    ax = res.set_index("Model").plot(kind="bar", figsize=(12, 6), ylim=(0, 1.05),
                                     title="URL Branch - Model Performance Comparison")
    ax.legend(loc="lower right")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(p.results / "model_comparison.png", dpi=150)
    plt.close()
    plot_confusions(y, preds, p.results / "confusion_matrices.png", "")

    best = res.loc[0, "Model"]
    joblib.dump(models[best], p.best_model)
    p.best_name.write_text(json.dumps({"best_model": best}))
    print(f"[eval] best by recall: {best} -> {p.best_model}")


# ----------------------------------------------------------------------------- explainability
def _found(words, url):
    # Keep the explanation consistent with the notebook's full-URL keyword features.
    low = normalize(url).lower()
    hits = [w for w in words if w in low]
    return ", ".join(hits) if hits else "none"


# feature -> (describe(value, url) -> what the URL looks like,
#             why a high/odd value is a phishing warning sign)
FEATURE_TEXT = {
    
"url_length": (
    lambda v, u: f"The URL is {int(v)} character(s) long",
    "URL length is one of the structural characteristics considered by the model"
),

"hostname_length": (
    lambda v, u: f"The website name (host) is {int(v)} character(s) long",
    "Hostname length is a structural characteristic considered by the model"
),

"path_length": (
    lambda v, u: f"The path after the domain is {int(v)} character(s) long",
    "Path length describes how much content appears after the domain; its influence depends on the model's learned patterns"
),

"query_length": (
    lambda v, u: f"The query string is {int(v)} character(s) long",
    "Query length measures the amount of data included after the question mark"
),

"fragment_length": (
    lambda v, u: f"The URL fragment is {int(v)} character(s) long",
    "Fragment length measures the content appearing after the hash symbol"
),

"path_depth": (
    lambda v, u: f"The path contains {int(v)} folder level(s)",
    "Path depth describes how deeply the requested resource is nested"
),

"dot_count": (
    lambda v, u: f"The URL contains {int(v)} dot(s)",
    "Dot count describes the URL's domain and subdomain structure"
),

"hostname_hyphen_count": (
    lambda v, u: f"The hostname contains {int(v)} hyphen(s)",
    "Hyphen count describes the use of separators in the hostname"
),

"subdomain_count": (
    lambda v, u: f"The URL contains {int(v)} subdomain level(s)",
    "Subdomain count describes the hostname's hierarchical structure"
)}


def describe_feature(name, value, url):
    if name in FEATURE_TEXT:
        return FEATURE_TEXT[name][0](value, url), FEATURE_TEXT[name][1]
    return f"{name} = {value:g}", "this feature influenced the model"


def strength_word(share):
    return "major" if share >= 0.20 else "moderate" if share >= 0.08 else "minor"


def verdict_text(prob, threshold):
    if prob >= 0.90:
        level = "Very likely phishing - do not open"
    elif prob >= 0.70:
        level = "Likely phishing - avoid"
    elif prob >= threshold:
        level = "Suspicious - treat with caution"
    elif prob >= 0.30:
        level = "Probably safe, but a few warning signs"
    else:
        level = "Looks legitimate"
    return ("PHISHING" if prob >= threshold else "LEGITIMATE"), level


# Well-known sites. The URL-only model can misjudge ordinary links to these (tracking params etc.).
# Add your own, one per line, in trusted_domains.txt next to this script.
TRUSTED_BUILTIN = {
    "google.com", "youtube.com", "facebook.com", "instagram.com", "microsoft.com", "live.com",
    "office.com", "outlook.com", "apple.com", "icloud.com", "amazon.com", "amazon.in",
    "wikipedia.org", "github.com", "linkedin.com", "twitter.com", "x.com", "netflix.com",
    "paypal.com", "yahoo.com", "reddit.com", "whatsapp.com", "stackoverflow.com", "zoom.us",
    "dropbox.com", "adobe.com", "bing.com", "openai.com", "anthropic.com", "flipkart.com",
    "irctc.co.in", "sbi.co.in", "hdfcbank.com", "icicibank.com",
}


def load_trusted(p):
    trusted = set(TRUSTED_BUILTIN)
    f = p.base / "trusted_domains.txt"
    if f.exists():
        trusted |= {l.strip().lower() for l in f.read_text(encoding="utf-8").splitlines()
                    if l.strip() and not l.startswith("#")}
    return trusted


def is_trusted(url, trusted):
    """Only the bare domain (and www.) counts, so sub-sites like sites.google.com are NOT trusted."""
    reg = registered_domain(url)
    return bool(reg) and hostname(url) == reg and reg in trusted


class Explainer:
    """Wraps the best saved model + a SHAP explainer so we can explain any URL."""

    def __init__(self, p):
        try:
            import shap
        except ImportError as e:
            raise SystemExit("SHAP is not installed. Run:  pip install shap") from e
        from sklearn.pipeline import Pipeline
        self.p = p
        self.cols = json.loads(p.feature_list.read_text())
        self.model = joblib.load(p.best_model)
        self.name = (json.loads(p.best_name.read_text())["best_model"]
                     if p.best_name.exists() else "Best URL Model")
        self.is_pipeline = isinstance(self.model, Pipeline)
        if self.is_pipeline:        # logistic regression: explain in scaled space
            self.scaler = self.model.named_steps["scaler"]
            clf = self.model.named_steps["model"]
            if p.train.exists():
                bg = pd.read_csv(p.train, usecols=self.cols)
                bg = bg.sample(min(300, len(bg)), random_state=SEED)
            else:
                bg = pd.DataFrame(np.zeros((1, len(self.cols))), columns=self.cols)
            self.explainer = shap.LinearExplainer(clf, self.scaler.transform(bg[self.cols]))
        else:                       # tree models
            self.explainer = shap.TreeExplainer(self.model)

    def shap_values(self, X):
        """SHAP values for the 'malicious' class: positive = pushes toward phishing."""
        X = X[self.cols]
        if self.is_pipeline:
            v = self.explainer.shap_values(self.scaler.transform(X))
        else:
            try:
                v = self.explainer.shap_values(X, check_additivity=False)
            except TypeError:
                v = self.explainer.shap_values(X)
        if isinstance(v, list):     # older SHAP: [class0, class1]
            v = v[1]
        v = np.asarray(v)
        if v.ndim == 3:             # newer SHAP: (n, features, classes)
            v = v[:, :, 1]
        return v

    def predict(self, X):
        return self.model.predict_proba(X[self.cols])[:, 1]


def explain(p):
    """Global explanation: which signals the model relies on, in plain English."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    ex = Explainer(p)
    test = pd.read_csv(p.test)
    X = test[ex.cols]
    if len(X) > 2000:
        X = X.sample(2000, random_state=SEED)
    vals = ex.shap_values(X)

    shap.summary_plot(vals, X, show=False)
    plt.tight_layout()
    plt.savefig(p.results / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    shap.summary_plot(vals, X, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(p.results / "shap_importance_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(vals).mean(axis=0)
    share = mean_abs / mean_abs.sum()
    order = np.argsort(-mean_abs)
    table = pd.DataFrame({"feature": np.array(ex.cols)[order], "mean_abs_shap": mean_abs[order],
                          "share_of_total": share[order]})
    table.to_csv(p.results / "shap_feature_importance.csv", index=False)

    lines = [f"What the {ex.name} model pays attention to (SHAP, {len(X)} test URLs)", ""]
    for rank, i in enumerate(order[:10], 1):
        f = ex.cols[i]
        x = X[f].to_numpy(dtype=float)
        if x.std() > 0 and vals[:, i].std() > 0:
            corr = np.corrcoef(x, vals[:, i])[0, 1]
            tendency = ("higher values push toward PHISHING" if corr > 0.1 else
                        "higher values push toward LEGITIMATE" if corr < -0.1 else
                        "effect depends on the value (not a simple up/down)")
        else:
            tendency = "little variation in the data"
        meaning = FEATURE_TEXT.get(f, (None, ""))[1]
        lines.append(f"{rank:>2}. {f}  ({share[i] * 100:.1f}% of the model's attention)")
        lines.append(f"      {tendency}" + (f"; {meaning}" if meaning else ""))
    text = "\n".join(lines)
    (p.results / "global_explanation.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[explain] plots + tables saved in {p.results}")


def explain_url(ex, url, threshold=0.5, top=4, plot_dir=None, trusted=frozenset()):
    """Predict one URL and return a human-readable report string."""
    X = build_features([url])
    prob = float(ex.predict(X)[0])
    vals = ex.shap_values(X)[0]
    label, level = verdict_text(prob, threshold)
    total = np.abs(vals).sum() or 1.0
    row = X.iloc[0]

    def line(i):
        f = ex.cols[i]
        what, why = describe_feature(f, row[f], url)
        return what, why, strength_word(abs(vals[i]) / total)

    order = np.argsort(-np.abs(vals))
    toward_bad = [i for i in order if vals[i] > 0][:top]
    toward_good = [i for i in order if vals[i] < 0][:top]

    known = is_trusted(url, trusted)
    if known:
        out = [f"URL:      {url}",
               f"Verdict:  LEGITIMATE  (trusted domain: {registered_domain(url)})",
               f"Model score: {prob * 100:.1f}% phishing - overridden, because this is a well-known site "
               "and the model only reads URL text (tracking parameters, odd formatting and "
               "dataset quirks can fool it).", ""]
    else:
        out = [f"URL:      {url}",
               f"Verdict:  {label}  ({prob * 100:.1f}% chance it is phishing)",
               f"Summary:  {level}", ""]
    if toward_bad:
        out.append("What the model reacted to (push toward PHISHING)" + (" - likely false alarm:" if known else ":"))
        for n, i in enumerate(toward_bad, 1):
            what, why, s = line(i)
            out.append(f"  {n}. [{s}] {what}")
            out.append(f"       usual reason this is a red flag: {why}")
        out.append("")
    if toward_good:
        out.append("What the model liked (push toward LEGITIMATE):")
        for n, i in enumerate(toward_good, 1):
            what, _, s = line(i)
            out.append(f"  {n}. [{s}] {what}")
        out.append("")
    out.append("Note: these reasons describe what the model learned from its training data, not proof. "
               "It only reads the URL text, not the page, so it can be wrong on real-world links.")

    if plot_dir is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        idx = list(order[:10])[::-1]
        names = [describe_feature(ex.cols[i], row[ex.cols[i]], url)[0][:60] for i in idx]
        colors = ["#d62728" if vals[i] > 0 else "#2ca02c" for i in idx]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(names, [vals[i] for i in idx], color=colors)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{label} ({prob * 100:.0f}%)  red = toward phishing, green = toward legitimate")
        fig.tight_layout()
        safe = re.sub(r"[^a-zA-Z0-9]+", "_", normalize(url))[:50].strip("_") or "url"
        path = Path(plot_dir) / f"explain_{safe}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        out.append(f"Chart saved: {path}")
    return "\n".join(out)


# ============================================================
# APPLICATION INTERFACE FOR URL BRANCH
# Used by Flask Backend and Agentic AI
# ============================================================

_URL_ARTIFACTS = None


def load_url_artifacts():
    """
    Load the saved URL model and SHAP explainer once.
    Avoids reloading the model for every prediction.
    """
    global _URL_ARTIFACTS

    if _URL_ARTIFACTS is None:
        p = Paths(DEFAULT_BASE)

        if not p.best_model.exists():
            raise FileNotFoundError(
                f"URL model not found: {p.best_model}"
            )

        if not p.feature_list.exists():
            raise FileNotFoundError(
                f"URL feature list not found: {p.feature_list}"
            )

        explainer = Explainer(p)
        trusted = load_trusted(p)

        _URL_ARTIFACTS = {
            "paths": p,
            "explainer": explainer,
            "trusted": trusted
        }

    return _URL_ARTIFACTS


def analyze_url(url: str, artifacts: dict = None) -> dict:
    """
    Public URL analysis interface.

    Accepts a URL and returns a JSON-serializable result.
    Does not train or retrain any model.
    """

    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please provide a valid URL.")

    url = url.strip()

    # Load saved model and SHAP artifacts
    artifacts = artifacts or load_url_artifacts()

    ex = artifacts["explainer"]
    trusted = artifacts["trusted"]

    # Extract the same features used during training
    X = build_features([url])[ex.cols]

    # Original model probability
    model_phishing_probability = float(ex.predict(X)[0])

    model_phishing_probability = max(
        0.0, min(1.0, model_phishing_probability)
    )

    model_legitimate_probability = (
        1.0 - model_phishing_probability
    )

    # Original model prediction
    model_prediction = (
        "PHISHING"
        if model_phishing_probability >= 0.5
        else "LEGITIMATE"
    )

    # Trusted-domain override
    trusted_override = is_trusted(url, trusted)

    if trusted_override:
        prediction = "LEGITIMATE"
        class_id = 0

        phishing_probability = 0.0
        legitimate_probability = 1.0

        risk_level = "LOW"
        confidence = 100.0

    else:
        prediction = model_prediction
        class_id = 1 if prediction == "PHISHING" else 0

        phishing_probability = model_phishing_probability
        legitimate_probability = model_legitimate_probability

        confidence = max(
            phishing_probability,
            legitimate_probability
        ) * 100

        if phishing_probability >= 0.70:
            risk_level = "HIGH"
        elif phishing_probability >= 0.50:
            risk_level = "MEDIUM"
        elif phishing_probability >= 0.30:
            risk_level = "LOW"
        else:
            risk_level = "LOW"

    # SHAP explanation
    shap_values = ex.shap_values(X)[0]
    row = X.iloc[0]

    total = float(np.abs(shap_values).sum()) or 1.0

    order = np.argsort(-np.abs(shap_values))

    explanation_factors = []

    for i in order:
        shap_value = float(shap_values[i])

        if shap_value == 0:
            continue

        feature_name = ex.cols[i]
        feature_value = row[feature_name]

        description, reason = describe_feature(
            feature_name,
            feature_value,
            url
        )

        importance = abs(shap_value) / total * 100

        explanation_factors.append({
            "feature": str(feature_name),
            "value": float(feature_value),
            "description": str(description),
            "reason": str(reason),
            "direction": (
                "PHISHING"
                if shap_value > 0
                else "LEGITIMATE"
            ),
            "strength": strength_word(abs(shap_value) / total),
            "shap_value": shap_value,
            "importance_percent": round(float(importance), 2)
        })

    # Human-readable explanation
    if trusted_override:
        explanation = (
            f"The URL belongs to the trusted domain "
            f"{registered_domain(url)}. The final verdict was "
            f"overridden to LEGITIMATE. The original model "
            f"phishing probability was "
            f"{model_phishing_probability * 100:.2f}%. "
        )
    else:
        _, summary = verdict_text(
            model_phishing_probability, 0.5
        )

        explanation = (
            f"{summary}. The model classified this URL as "
            f"{prediction}. "
        )

    explanation += (
        "SHAP explanations show which URL features influenced "
        "the model. They are not proof of malicious activity."
    )

    # Final structured result
    result = {
        "modality": "URL",

        "prediction": prediction,
        "class_id": int(class_id),
        "confidence": round(float(confidence), 2),

        "risk_level": risk_level,
        "risk_score": round(
            phishing_probability * 100, 2
        ),

        "legitimate_probability": round(
            legitimate_probability * 100, 2
        ),

        "phishing_probability": round(
            phishing_probability * 100, 2
        ),

        # Preserve the original model output separately
        "model_prediction": model_prediction,

        "model_phishing_probability": round(
            model_phishing_probability * 100, 2
        ),

        "model_legitimate_probability": round(
            model_legitimate_probability * 100, 2
        ),

        "trusted_domain_override": bool(trusted_override),

        "model": str(ex.name),

        "explanation": explanation,
        "explanation_factors": explanation_factors,

        "url": url
    }

    return result

def predict(p):
    """Type (or pass with --url) a URL -> verdict + plain-English reasons."""
    ex = Explainer(p)
    trusted = load_trusted(p)
    plot_dir = p.results if p.plot else None
    if p.urls:
        for u in p.urls:
            print("\n" + "=" * 78 + "\n" + explain_url(ex, u, p.threshold, p.top, plot_dir, trusted))
        return
    print(f"Phishing URL checker ({ex.name}). Enter a URL, or press Enter / type q to quit.")
    while True:
        try:
            u = input("\nURL> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u or u.lower() in ("q", "quit", "exit"):
            break
        print("\n" + explain_url(ex, u, p.threshold, p.top, plot_dir, trusted))


def external(p, label_col="Results"):
    """Test the best model on an outside dataset (PhishBench). Needs columns URL + label_col."""
    df = pd.read_csv(p.external)
    y = df[label_col].astype(int)         # assumed 1 = malicious, same as the notebook
    cols = json.loads(p.feature_list.read_text())
    # Same as Untitled.ipynb: its own extractor. Use --external-extractor training to
    # apply the training extractor instead.
    if EXTERNAL_EXTRACTOR == "training":
        X = build_features(df["URL"])[cols]
    else:
        X = pd.DataFrame(df["URL"].apply(extract_features_external).tolist())[cols]

    model = joblib.load(p.best_model)
    name = json.loads(p.best_name.read_text())["best_model"] if p.best_name.exists() else "Best URL Model"
    pred, prob = model.predict(X), model.predict_proba(X)[:, 1]

    res = pd.DataFrame([{"Model": name, **scores(y, pred, prob)}])
    print(res.round(4).to_string(index=False))
    print(classification_report(y, pred, target_names=["Legitimate", "Malicious"], digits=4))
    res.to_csv(p.results / "external_test_results.csv", index=False)
    plot_confusions(y, {name: pred}, p.results / "external_confusion_matrix.png",
                    "External Testing - PhishBench")

    out = df[["URL", label_col]].assign(Actual=y, Predicted=pred, Malicious_Probability=prob)
    out["Prediction_Status"] = out["Predicted"].map({1: "Malicious", 0: "Legitimate"})
    out.to_csv(p.results / "external_predictions.csv", index=False)
    print(f"[external] results saved in {p.results}")


STAGES = {"clean": clean, "features": features, "split": split,
          "train": train, "eval": evaluate, "explain": explain, "external": external}
ALL_STAGES = list(STAGES)            # what "all" runs, in order
EXTRA_STAGES = {"predict": predict}  # only run when asked for by name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stages", nargs="*", metavar="stage",
                    help=f"any of: {', '.join([*STAGES, *EXTRA_STAGES])}, all (default: all)")
    ap.add_argument("--base-dir", default=DEFAULT_BASE, help="project root (default: %(default)s)")
    ap.add_argument("--external-extractor", choices=["notebook", "training"], default="notebook",
                    help="feature extractor for the external test (default: notebook = Untitled.ipynb's)")
    ap.add_argument("--raw-csv", help="raw dataset (needs URL and ClassLabel columns)")
    ap.add_argument("--external-csv", help="external test dataset (needs URL and Results columns)")
    ap.add_argument("--url", action="append", default=[],
                    help="URL to check with the 'predict' stage (repeat for several; omit for interactive)")
    ap.add_argument("--plot", action="store_true", help="predict: also save a bar chart per URL")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="predict: phishing if probability >= this (default: 0.5)")
    ap.add_argument("--top", type=int, default=4, help="predict: reasons to list per direction (default: 4)")
    args = ap.parse_args()
    global EXTERNAL_EXTRACTOR
    EXTERNAL_EXTRACTOR = args.external_extractor

    requested = args.stages or ["all"]
    bad = [s for s in requested if s not in (*STAGES, *EXTRA_STAGES, "all")]
    if bad:
        ap.error(f"unknown stage(s): {', '.join(bad)}")

    p = Paths(args.base_dir, args.raw_csv, args.external_csv)
    p.urls, p.plot, p.threshold, p.top = args.url, args.plot, args.threshold, args.top
    stages = ALL_STAGES if "all" in requested else requested
    runners = {**STAGES, **EXTRA_STAGES}
    needs = {"clean": p.raw, "features": p.cleaned, "split": p.features, "train": p.train,
             "eval": p.test, "explain": p.best_model, "external": p.external,
             "predict": p.best_model}
    for s in stages:
        if s == "external" and "all" in requested and not p.external.exists():
            print(f"[external] skipped, {p.external} not found")
            continue
        if not needs[s].exists():
            ap.error(f"stage '{s}' needs {needs[s]}, which was not found. "
                     "Run the earlier stages first, or pass --raw-csv / --external-csv.")
        runners[s](p)


if __name__ == "__main__":
    main()
