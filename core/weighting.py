"""Perhitungan bobot Rank Order Centroid (ROC) dan bobot manual."""
from __future__ import annotations
import numpy as np
import pandas as pd


def default_rank_map(criteria: list[dict], roc_order: list[str] | None = None) -> dict[str, int]:
    codes = [x["code"] for x in criteria]
    order = [c for c in (roc_order or []) if c in codes]
    order += [c for c in codes if c not in order]
    return {code: rank for rank, code in enumerate(order, start=1)}


def calculate_roc_weights(rank_map: dict[str, int], criteria: list[dict]) -> pd.DataFrame:
    codes = [x["code"] for x in criteria]
    n = len(codes)
    if n < 1 or set(rank_map) != set(codes):
        raise ValueError("Peringkat harus mencakup seluruh kriteria aktif.")
    ranks = list(rank_map.values())
    if any(not isinstance(x, (int, np.integer)) for x in ranks) or sorted(ranks) != list(range(1, n+1)):
        raise ValueError(f"Peringkat harus berupa bilangan bulat unik dari 1 sampai {n}.")
    by_code = {code: sum(1/k for k in range(rank_map[code], n+1))/n for code in codes}
    lookup = {x["code"]: x for x in criteria}
    rows = [{"Kode": code, "Kriteria": lookup[code]["name"], "Aspek": lookup[code]["aspect"], "Peringkat": int(rank_map[code]), "Bobot": float(by_code[code])} for code in codes]
    result = pd.DataFrame(rows).sort_values("Peringkat").reset_index(drop=True)
    if not np.isclose(result.Bobot.sum(), 1.0, atol=1e-10):
        raise ArithmeticError("Total bobot ROC tidak sama dengan 1.")
    return result


def normalize_manual_weights(raw_weights: dict[str, float], criteria: list[dict]) -> pd.DataFrame:
    codes = [x["code"] for x in criteria]
    values = pd.Series(raw_weights, dtype=float).reindex(codes)
    if values.isna().any() or not np.isfinite(values).all():
        raise ValueError("Bobot manual semua kriteria wajib diisi dengan angka yang valid.")
    if (values < 0).any() or float(values.sum()) <= 0:
        raise ValueError("Bobot tidak boleh negatif dan total bobot harus lebih besar dari 0.")
    normalized = values / values.sum()
    lookup = {x["code"]: x for x in criteria}
    return pd.DataFrame([{"Kode":c,"Kriteria":lookup[c]["name"],"Aspek":lookup[c]["aspect"],"Bobot_Input":float(values[c]),"Bobot":float(normalized[c])} for c in codes])


def weights_series(weight_table: pd.DataFrame, criteria: list[dict]) -> pd.Series:
    codes = [x["code"] for x in criteria]
    if not {"Kode", "Bobot"}.issubset(weight_table.columns):
        raise ValueError("Tabel bobot harus memiliki kolom Kode dan Bobot.")
    values = pd.to_numeric(weight_table.set_index("Kode")["Bobot"], errors="coerce").reindex(codes)
    if values.isna().any() or (values < 0).any() or not np.isfinite(values).all() or values.sum() <= 0:
        raise ValueError("Bobot tidak lengkap atau tidak valid.")
    return values / values.sum()
