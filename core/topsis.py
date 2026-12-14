"""Perhitungan TOPSIS."""
from __future__ import annotations
import numpy as np
import pandas as pd


def calculate_topsis(decision_matrix: pd.DataFrame, weights: pd.Series | dict[str,float], criteria: list[dict], alternatives: list[dict]) -> dict:
    if decision_matrix is None or decision_matrix.empty:
        raise ValueError("Matriks keputusan kosong.")
    codes = [x["code"] for x in criteria]
    matrix = decision_matrix.reindex(columns=codes).astype(float)
    if matrix.isna().any().any() or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Matriks keputusan memiliki nilai kosong atau tidak valid.")
    w = pd.Series(weights, dtype=float).reindex(codes)
    if w.isna().any() or (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("Bobot tidak lengkap atau tidak valid.")
    w = w / w.sum()
    norms = np.sqrt((matrix**2).sum(axis=0))
    if (norms <= 0).any():
        raise ValueError("Terdapat kolom dengan norma nol: " + ", ".join(norms[norms<=0].index))
    normalized = matrix.div(norms, axis="columns")
    weighted = normalized.mul(w, axis="columns")
    attr_map = {x["code"]: str(x.get("attribute", "BENEFIT")).upper() for x in criteria}
    ideal_pos, ideal_neg = {}, {}
    for code in codes:
        attr = attr_map[code]
        if attr == "BENEFIT":
            ideal_pos[code], ideal_neg[code] = weighted[code].max(), weighted[code].min()
        elif attr == "COST":
            ideal_pos[code], ideal_neg[code] = weighted[code].min(), weighted[code].max()
        else:
            raise ValueError(f"Atribut {code} harus BENEFIT atau COST.")
    positive = pd.Series(ideal_pos, dtype=float)
    negative = pd.Series(ideal_neg, dtype=float)
    d_pos = np.sqrt(((weighted-positive)**2).sum(axis=1))
    d_neg = np.sqrt(((weighted-negative)**2).sum(axis=1))
    denom = d_pos+d_neg
    pref = pd.Series(np.where(denom.to_numpy()==0, 0.5, d_neg/denom), index=matrix.index, name="Nilai Preferensi")
    alt_code = {x["name"]: x["code"] for x in alternatives}
    results = pd.DataFrame({
        "Kode Alternatif":[alt_code.get(str(x), "") for x in pref.index],
        "Alternatif":pref.index,
        "D+":d_pos.values,
        "D-":d_neg.values,
        "Nilai Preferensi":pref.values,
    })
    results["Peringkat"] = results["Nilai Preferensi"].rank(method="min", ascending=False).astype(int)
    results = results.sort_values(["Peringkat", "Alternatif"]).reset_index(drop=True)
    ideal_table = pd.DataFrame({"A+ (Ideal Positif)":positive, "A- (Ideal Negatif)":negative})
    distance = results[["Kode Alternatif","Alternatif","D+","D-","Nilai Preferensi","Peringkat"]].copy()
    return {
        "decision_matrix": matrix,
        "normalized_matrix": normalized,
        "weighted_normalized_matrix": weighted,
        "ideal_solutions": ideal_table,
        "distance_positive": d_pos,
        "distance_negative": d_neg,
        "preference": pref,
        "distance_table": distance,
        "results": results,
        "weights": w,
    }
