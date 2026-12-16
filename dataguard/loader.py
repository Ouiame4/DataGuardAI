"""Chargement de jeux de données multi-formats."""
from __future__ import annotations

import csv
import io
import json
import pickle  # noqa: F401 - le chargement est délégué à pandas
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".csv": "CSV",
    ".tsv": "TSV",
    ".txt": "Texte délimité",
    ".xlsx": "Excel",
    ".xlsm": "Excel avec macros",
    ".xls": "Excel ancien format",
    ".json": "JSON",
    ".parquet": "Parquet",
    ".pqt": "Parquet",
    ".feather": "Feather",
    ".pkl": "Pickle",
    ".pickle": "Pickle",
}

_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
_DELIMITERS = (",", ";", "\t", "|")


@dataclass
class LoadedData:
    """Contient une ou plusieurs tables chargées depuis le fichier source."""
    frames: dict[str, pd.DataFrame]
    format: str
    source_name: str
    notes: list[str] = field(default_factory=list)

    @property
    def primary(self) -> pd.DataFrame:
        if not self.frames:
            raise ValueError("Aucune table exploitable dans le fichier.")
        return next(iter(self.frames.values()))


def load_any_file(name: str, data: bytes) -> LoadedData:
    """Charge un fichier tabulaire à partir de son nom et de ses octets."""
    if not data:
        raise ValueError("Le fichier est vide.")

    extension = Path(name).suffix.lower()
    try:
        if extension in {".csv", ".tsv", ".txt"}:
            return _load_delimited(name, data, preferred="\t" if extension == ".tsv" else None)
        if extension in {".xlsx", ".xlsm", ".xls"}:
            return _load_excel(name, data)
        if extension == ".json":
            return _load_json(name, data)
        if extension in {".parquet", ".pqt"}:
            return _load_binary(name, data, "Parquet", pd.read_parquet)
        if extension == ".feather":
            return _load_binary(name, data, "Feather", pd.read_feather)
        if extension in {".pkl", ".pickle"}:
            loaded = _load_binary(name, data, "Pickle", pd.read_pickle)
            loaded.notes.append(
                "Attention : un fichier Pickle non fiable peut exécuter du code lors de son chargement. "
                "N'importez que des fichiers provenant d'une source de confiance."
            )
            return loaded
    except Exception as exc:  # conversion en message compréhensible dans l'interface
        if isinstance(exc, ValueError) and str(exc).startswith("Échec du chargement"):
            raise
        raise ValueError(f"Échec du chargement de « {name} » : {exc}") from exc

    # Extension inconnue : essayer le texte délimité, puis le JSON.
    errors: list[str] = []
    for loader in (
        lambda: _load_delimited(name, data),
        lambda: _load_json(name, data),
    ):
        try:
            result = loader()
            result.notes.insert(0, "Extension inconnue : le format a été détecté par le contenu.")
            return result
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))
    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    raise ValueError(
        f"Format non reconnu pour « {name} ». Extensions prises en charge : {supported}. "
        f"Détails : {' | '.join(errors)}"
    )


def load_uploaded_file(uploaded_file) -> LoadedData:
    """Adaptateur pratique pour un objet UploadedFile de Streamlit."""
    return load_any_file(uploaded_file.name, uploaded_file.getvalue())


def _unique_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Garantit des noms de colonnes textuels et uniques."""
    result = df.copy()
    seen: dict[str, int] = {}
    names = []
    for raw_name in result.columns:
        base = str(raw_name).strip() or "colonne_sans_nom"
        count = seen.get(base, 0)
        seen[base] = count + 1
        names.append(base if count == 0 else f"{base}_{count + 1}")
    result.columns = names
    return result


def _sniff_delimiter(sample: str) -> str | None:
    sample = sample.lstrip("\ufeff")
    if not sample.strip():
        return None
    try:
        return csv.Sniffer().sniff(sample[:12000], delimiters="".join(_DELIMITERS)).delimiter
    except csv.Error:
        lines = [line for line in sample.splitlines()[:30] if line.strip()]
        if not lines:
            return None
        counts = {delimiter: sum(line.count(delimiter) for line in lines) for delimiter in _DELIMITERS}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else None


def _load_delimited(name: str, data: bytes, preferred: str | None = None) -> LoadedData:
    decoded_sample = None
    chosen_encoding = None
    for encoding in _ENCODINGS:
        try:
            decoded_sample = data[:20000].decode(encoding)
            chosen_encoding = encoding
            break
        except UnicodeDecodeError:
            continue
    if decoded_sample is None or chosen_encoding is None:
        raise ValueError("Impossible de détecter l'encodage du fichier texte.")

    delimiter = preferred or _sniff_delimiter(decoded_sample)
    last_error: Exception | None = None
    df = None
    for encoding in _ENCODINGS:
        try:
            if delimiter:
                df = pd.read_csv(io.BytesIO(data), sep=delimiter, encoding=encoding, low_memory=False)
            else:
                df = pd.read_csv(
                    io.BytesIO(data), sep=None, engine="python", encoding=encoding
                )
            chosen_encoding = encoding
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    if df is None:
        raise ValueError(f"Lecture du fichier texte impossible : {last_error}")
    if df.empty and len(df.columns) == 0:
        raise ValueError("Le fichier texte ne contient aucune table exploitable.")

    df = _unique_column_names(df)
    notes = [f"Encodage détecté : {chosen_encoding}."]
    notes.append(f"Séparateur détecté : {delimiter!r}." if delimiter else "Séparateur non détecté explicitement.")
    return LoadedData({"Données": df}, "Texte délimité", name, notes)


def _load_excel(name: str, data: bytes) -> LoadedData:
    excel = pd.ExcelFile(io.BytesIO(data))
    frames: dict[str, pd.DataFrame] = {}
    for sheet in excel.sheet_names:
        frame = excel.parse(sheet_name=sheet)
        frame = frame.dropna(axis=0, how="all").dropna(axis=1, how="all")
        if not frame.empty and len(frame.columns) > 0:
            frames[str(sheet)] = _unique_column_names(frame)
    if not frames:
        raise ValueError("Le classeur ne contient aucune feuille avec des données.")
    notes = [f"{len(excel.sheet_names)} feuille(s) détectée(s), {len(frames)} exploitable(s)."]
    return LoadedData(frames, "Excel", name, notes)


def _load_json(name: str, data: bytes) -> LoadedData:
    decoded = None
    for encoding in _ENCODINGS:
        try:
            decoded = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        raise ValueError("Encodage JSON non reconnu.")

    obj = json.loads(decoded.lstrip("\ufeff"))
    if isinstance(obj, list):
        frame = pd.json_normalize(obj)
    elif isinstance(obj, dict):
        frame = None
        for key in ("data", "records", "rows", "items", "results", "values"):
            value = obj.get(key)
            if isinstance(value, list):
                frame = pd.json_normalize(value)
                break
        if frame is None:
            values = list(obj.values())
            if obj and all(isinstance(value, list) for value in values):
                lengths = {len(value) for value in values}
                if len(lengths) == 1:
                    frame = pd.DataFrame(obj)
            if frame is None:
                frame = pd.json_normalize([obj])
    else:
        raise ValueError("Le JSON doit contenir un objet ou une liste d'enregistrements.")

    if frame.empty and len(frame.columns) == 0:
        raise ValueError("Le JSON ne contient aucune donnée tabulaire exploitable.")
    frame = _unique_column_names(frame)
    return LoadedData({"Données": frame}, "JSON", name, ["Les objets JSON imbriqués ont été aplatis si nécessaire."])


def _load_binary(
    name: str,
    data: bytes,
    label: str,
    reader: Callable,
) -> LoadedData:
    frame = reader(io.BytesIO(data))
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"Le fichier {label} ne contient pas une table Pandas.")
    if frame.empty and len(frame.columns) == 0:
        raise ValueError(f"Le fichier {label} ne contient aucune donnée exploitable.")
    return LoadedData({"Données": _unique_column_names(frame)}, label, name)
