import json

import pandas as pd

from dataguard.html_report import build_html_report, build_json_report
from dataguard.profile import build_dataset_profile


def test_json_export_is_valid_and_contains_local_profile():
    frame = pd.DataFrame({"value": [1, None, 3]})
    profile = build_dataset_profile(frame, "sample.csv")
    payload = json.loads(build_json_report(profile, None, None, None))
    assert payload["dataset"]["source_name"] == "sample.csv"
    assert payload["dataset"]["total_nulls"] == 1


def test_html_export_contains_dataset_and_title():
    frame = pd.DataFrame({"value": [1, 2, 3]})
    profile = build_dataset_profile(frame, "sample.csv")
    html = build_html_report(profile, None, None, None, frame)
    assert "DataGuard AI" in html
    assert "sample.csv" in html
    assert "Valeurs manquantes" in html
