import io
import json

import pandas as pd
import pytest

from dataguard.loader import load_any_file


def test_load_csv():
    loaded = load_any_file("data.csv", b"a,b,c\n1,2,3\n4,5,6\n")
    assert loaded.format == "Texte délimité"
    assert loaded.primary.shape == (2, 3)
    assert list(loaded.primary.columns) == ["a", "b", "c"]


def test_load_semicolon_csv():
    loaded = load_any_file("data.csv", "nom;ville\nAmine;Tanger\n".encode("utf-8"))
    assert list(loaded.primary.columns) == ["nom", "ville"]
    assert loaded.primary.iloc[0]["ville"] == "Tanger"


def test_load_tsv():
    loaded = load_any_file("data.tsv", b"id\tvalue\n1\tA\n2\tB\n")
    assert loaded.primary.shape == (2, 2)
    assert loaded.primary.iloc[1]["value"] == "B"


def test_load_latin1_csv():
    loaded = load_any_file("villes.csv", "ville;region\nTanger;Nord\nTétouan;Nord\n".encode("cp1252"))
    assert "Tétouan" in loaded.primary["ville"].tolist()


def test_load_json_list_and_nested_fields():
    payload = json.dumps([
        {"id": 1, "client": {"ville": "Tanger"}},
        {"id": 2, "client": {"ville": "Rabat"}},
    ]).encode("utf-8")
    loaded = load_any_file("data.json", payload)
    assert loaded.primary.shape == (2, 2)
    assert "client.ville" in loaded.primary.columns


def test_load_json_column_oriented_object():
    loaded = load_any_file("data.json", b'{"id":[1,2],"label":["a","b"]}')
    assert loaded.primary.shape == (2, 2)


def test_load_unknown_extension_falls_back_to_text():
    loaded = load_any_file("data.data", b"a,b\n1,2\n")
    assert loaded.primary.shape == (1, 2)
    assert loaded.notes


def test_load_excel_multiple_sheets():
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame({"x": [1, 2]}).to_excel(writer, sheet_name="Feuille A", index=False)
        pd.DataFrame({"y": [3]}).to_excel(writer, sheet_name="Feuille B", index=False)
    loaded = load_any_file("classeur.xlsx", output.getvalue())
    assert set(loaded.frames) == {"Feuille A", "Feuille B"}
    assert loaded.frames["Feuille A"].shape == (2, 1)


def test_empty_file_raises():
    with pytest.raises(ValueError, match="vide"):
        load_any_file("vide.csv", b"")


def test_duplicate_column_names_are_made_unique():
    loaded = load_any_file("doublons.csv", b"x,x\n1,2\n")
    assert len(set(loaded.primary.columns)) == 2
    assert list(loaded.primary.columns) == ["x", "x.1"]
