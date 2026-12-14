"""Agregasi arithmetic"""
from __future__ import annotations
import pandas as pd


def aggregate_mean(responses: pd.DataFrame, criteria: list[dict], alternatives: list[dict]) -> pd.DataFrame:
    if responses is None or responses.empty:
        raise ValueError("Belum ada data responden untuk diagregasi.")
    codes = [x["code"] for x in criteria]
    names = [x["name"] for x in alternatives]
    required = {"Alternatif", *codes}
    missing = required.difference(responses.columns)
    if missing:
        raise ValueError("Kolom data tidak lengkap: " + ", ".join(sorted(missing)))
    work = responses.copy()
    for code in codes:
        work[code] = pd.to_numeric(work[code], errors="coerce")
    means = work.groupby("Alternatif", dropna=False)[codes].mean().reindex(names)
    if means.isna().any().any():
        missing_cells = [f"{alt} / {code}" for alt in means.index for code in codes if pd.isna(means.loc[alt, code])]
        raise ValueError("Tidak ada jawaban valid pada: " + "; ".join(missing_cells[:12]) + (" ..." if len(missing_cells)>12 else ""))
    means.index.name = "Alternatif"
    return means.astype(float)


def valid_response_counts(responses: pd.DataFrame, criteria: list[dict], alternatives: list[dict]) -> pd.DataFrame:
    codes = [x["code"] for x in criteria]
    names = [x["name"] for x in alternatives]
    return responses.groupby("Alternatif")[codes].count().reindex(names)
