"""
Feature extraction for the backend: 16 LegitPhish features + 29 suspicious-domain features.

The 16 original features are the same re-implementation used in ml/robustness.py
(orig_features); the 29 novel features come from ml/novelty_features.py, which is copied
into the Docker image unchanged. tests/test_api.py checks that this module produces exactly
the same feature vector as the research code.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlsplit

import pandas as pd

from novelty_features import FEATURE_FAMILIES, SDRS_WEIGHTS, extract_url_features

POPULAR_TLDS = {"com", "org", "net", "edu", "gov"}
SUSP_EXT = ("exe", "zip", "bin", "apk", "cmd", "js", "rar", "scr", "bat", "msi")
_IP_RE = re.compile(r"(\d{1,3}\.){3}\d{1,3}")
_EXT_RE = re.compile(r"\.(%s)$" % "|".join(SUSP_EXT))

# Plain-language names for the indicators shown in the dashboard
INDICATOR_LABELS = {
    "ip_literal_host": "Uses an IP address instead of a domain name",
    "login_in_host_flag": "Login / account word in the domain",
    "login_in_path_flag": "Login / account word in the path",
    "path_has_password_word": "Password word in the path",
    "server_script_form_flag": "Points to a server-side form script (.php, .asp, wp-admin)",
    "credential_harvest_combo": "Login word combined with another warning sign",
    "tld_token_in_subdomain": "TLD-like token (com, net) inside the subdomain",
    "full_domain_in_subdomain": "A full domain name hidden in the subdomain",
    "random_looking_subdomain": "Random-looking subdomain",
    "brand_in_subdomain_flag": "Brand name in the subdomain of an unrelated site",
    "brand_in_path_flag": "Brand name in the path of an unrelated site",
    "brand_domain_mismatch_flag": "Brand name on a domain the brand does not own",
    "brand_combo_domain_flag": "Brand name combined with extra words in the domain",
    "typosquat_flag": "Domain is 1-2 letters away from a known brand (typosquatting)",
    "free_hosting_flag": "Hosted on a free website builder / hosting platform",
    "risky_tld_flag": "Top-level domain often abused for phishing",
    "punycode_flag": "Punycode (look-alike characters) in the host",
    "userinfo_at_symbol_flag": "'@' trick before the host name",
    "nonstandard_port_flag": "Non-standard port number",
    "url_shortener_flag": "URL shortener",
    "path_double_slash_flag": "Double slash '//' inside the path",
}
FAMILY_OF = {f: fam for fam, feats in FEATURE_FAMILIES.items() for f in feats}


def _entropy(s: str) -> float:
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in Counter(s).values()) if n else 0.0


def orig_features(url: str) -> dict:
    p = urlsplit(url)
    h = p.netloc
    labels = h.split(".") if h else [""]
    nd = sum(ch.isdigit() for ch in url)
    tld = labels[-1] if len(labels) > 1 else ""
    return {
        "url_length": len(url),
        "has_ip_address": int(bool(_IP_RE.search(h))),
        "dot_count": url.count("."),
        "https_flag": int(url.lower().startswith("https")),
        "url_entropy": _entropy(url),
        "token_count": len(re.split(r"[/.]", url)),
        "subdomain_count": max(len(labels) - 2, 0),
        "query_param_count": len(p.query.split("&")) if p.query else 1,
        "tld_length": len(tld),
        "path_length": len(p.path),
        "has_hyphen_in_domain": int("-" in h),
        "number_of_digits": nd,
        "tld_popularity": int(tld.split(":")[0] in POPULAR_TLDS),
        "suspicious_file_extension": int(bool(_EXT_RE.search(p.path.lower()))),
        "domain_name_length": len(labels[-2]) if len(labels) > 1 else len(h),
        "percentage_numeric_chars": nd / len(url) * 100 if url else 0.0,
    }


def featurize_one(url: str, columns: list[str]) -> tuple[pd.DataFrame, dict]:
    """Return a one-row DataFrame in the model's column order, plus the raw novel features."""
    novel = extract_url_features(url)
    novel["sdrs_score"] = (sum(novel[c] * w for c, w in SDRS_WEIGHTS.items())
                           / sum(SDRS_WEIGHTS.values()) * 100)
    row = {**orig_features(url), **novel}
    return pd.DataFrame([row])[columns].astype(float), novel


def indicators(novel: dict) -> list[dict]:
    return [{"feature": f, "family": FAMILY_OF.get(f, ""), "description": label}
            for f, label in INDICATOR_LABELS.items() if novel.get(f)]
