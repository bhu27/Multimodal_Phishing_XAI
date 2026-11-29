#!/usr/bin/env python3
"""
URL branch of the phishing detector: clean -> features -> split -> train -> eval -> external.

Usage:
    python url_branch.py all                    # clean .. eval (+ external if the file exists)
    python url_branch.py train                  # run a single stage
    python url_branch.py eval external          # run several stages in order
    python url_branch.py all --base-dir D:\\mini
"""
import argparse
import ipaddress
import json
import math
import re
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import joblib
import pandas as pd
import tldextract
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)

DEFAULT_BASE = Path(r"C:\Users\BHUMIKA.G\Desktop\mini")
TARGET = "is_malicious"          # 1 = malicious, 0 = legitimate
SEED = 42
DATA_FOLDER = "url_dataset"       # folder under the base dir that holds the datasets
EXTERNAL_EXTRACTOR = "notebook"   # set by --external-extractor

# ----------------------------------------------------------------------------- features
SUSPICIOUS_WORDS = ["login", "signin", "verify", "verification", "account", "secure", "update",
                    "password", "banking", "confirm", "wallet", "recover", "authenticate",
                    "support", "webscr", "credential", "suspend", "unlock"]
BRAND_WORDS = ["paypal", "google", "facebook", "instagram", "microsoft", "apple", "amazon",
               "netflix", "linkedin", "whatsapp", "telegram", "metamask", "binance",
               "coinbase", "outlook", "icloud"]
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
        self.raw = Path(raw) if raw else base / DATA_FOLDER / "url_features_extracted1.csv"
        self.external = Path(external) if external else base / DATA_FOLDER / "external" / "phishbench.csv"
        d = base / DATA_FOLDER / "processed"
        self.cleaned, self.features = d / "cleaned_url_dataset.csv", d / "url_feature_dataset.csv"
        self.train, self.test = d / "train_dataset.csv", d / "test_dataset.csv"
        self.models = base / "models"
        self.results = base / "results" / "url"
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
    import matplotlib
    matplotlib.use("Agg")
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
          "train": train, "eval": evaluate, "external": external}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stages", nargs="*", metavar="stage",
                    help=f"any of: {', '.join(STAGES)}, all (default: all)")
    ap.add_argument("--base-dir", default=DEFAULT_BASE, help="project root (default: %(default)s)")
    ap.add_argument("--external-extractor", choices=["notebook", "training"], default="notebook",
                    help="feature extractor for the external test (default: notebook = Untitled.ipynb's)")
    ap.add_argument("--raw-csv", help="raw dataset (needs URL and ClassLabel columns)")
    ap.add_argument("--external-csv", help="external test dataset (needs URL and Results columns)")
    args = ap.parse_args()
    global EXTERNAL_EXTRACTOR
    EXTERNAL_EXTRACTOR = args.external_extractor

    requested = args.stages or ["all"]
    bad = [s for s in requested if s not in (*STAGES, "all")]
    if bad:
        ap.error(f"unknown stage(s): {', '.join(bad)}")

    p = Paths(args.base_dir, args.raw_csv, args.external_csv)
    stages = list(STAGES) if "all" in requested else requested
    needs = {"clean": p.raw, "features": p.cleaned, "split": p.features, "train": p.train,
             "eval": p.test, "external": p.external}
    for s in stages:
        if s == "external" and "all" in requested and not p.external.exists():
            print(f"[external] skipped, {p.external} not found")
            continue
        if not needs[s].exists():
            ap.error(f"stage '{s}' needs {needs[s]}, which was not found. "
                     "Check the file name/location or pass --raw-csv / --external-csv.")
        STAGES[s](p)


if __name__ == "__main__":
    main()