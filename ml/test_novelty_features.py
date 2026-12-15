"""Unit tests for the 29 suspicious-domain features.

Every expected value below was worked out by hand from the URL string,
so the tests check that the extractor does what the paper describes.
Run:  python -m pytest -q ml/test_novelty_features.py
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import novelty_features as nf  # noqa: E402

CASES = [
    ("http://192.168.4.2/paypal/login.php",
     dict(ip_literal_host=1, login_in_path_flag=1, server_script_form_flag=1,
          brand_in_path_flag=1, brand_domain_mismatch_flag=1,
          credential_harvest_combo=1, subdomain_depth=0)),
    ("https://www.paypal.com/signin",
     dict(ip_literal_host=0, brand_domain_mismatch_flag=0, brand_in_path_flag=0,
          typosquat_flag=0, credential_harvest_combo=0, login_in_path_flag=1)),
    ("https://paypal.com.secure-login.xyz/verify",
     dict(full_domain_in_subdomain=1, tld_token_in_subdomain=1, brand_in_subdomain_flag=1,
          risky_tld_flag=1, login_in_host_flag=1, credential_harvest_combo=1,
          subdomain_depth=2, host_hyphen_count=1)),
    ("http://paypa1.com/account", dict(typosquat_flag=1, credential_harvest_combo=1)),
    ("https://metamsk01.weebly.com/", dict(free_hosting_flag=1, typosquat_flag=1)),
    ("http://xn--pypal-4ve.com/", dict(punycode_flag=1)),
    ("http://user@evil.com:8080/a//b?x=%20%2F",
     dict(userinfo_at_symbol_flag=1, nonstandard_port_flag=1,
          path_double_slash_flag=1, percent_encoding_count=2)),
    ("https://bit.ly/3abc", dict(url_shortener_flag=1)),
    ("http://0x7f000001/x", dict(ip_literal_host=1)),
    ("https://status.example.com/groups", dict(brand_domain_mismatch_flag=0)),
    ("https://paypal-secure.com/",
     dict(brand_combo_domain_flag=1, brand_domain_mismatch_flag=1, host_hyphen_count=1)),
    ("https://a8f3k2q9z7x1m4p6w2e5.example.com/",
     dict(random_looking_subdomain=1, longest_subdomain_label=20)),
]


@pytest.mark.parametrize("url,expected", CASES)
def test_hand_worked_examples(url, expected):
    got = nf.extract_url_features(url)
    for key, value in expected.items():
        assert got[key] == pytest.approx(value), f"{url}: {key}"


def test_feature_count_is_29():
    df = nf.add_novel_features(pd.DataFrame({"URL": ["https://www.google.com/"]}))
    assert len(nf.NOVEL_FEATURES) == 29
    assert all(c in df.columns for c in nf.NOVEL_FEATURES)


def test_sdrs_range_and_zero_for_brand_home():
    df = nf.add_novel_features(pd.DataFrame(
        {"URL": ["https://www.google.com/", "http://192.168.4.2/paypal/login.php"]}))
    assert df.sdrs_score.iloc[0] == 0
    assert 0 < df.sdrs_score.iloc[1] <= 100


def test_deterministic():
    url = "https://paypal.com.secure-login.xyz/verify"
    assert nf.extract_url_features(url) == nf.extract_url_features(url)
