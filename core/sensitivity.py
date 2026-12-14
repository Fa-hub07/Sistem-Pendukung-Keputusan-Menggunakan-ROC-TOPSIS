"""Uji sensitivitas."""
from __future__ import annotations
import pandas as pd
from .topsis import calculate_topsis


def run_sensitivity(matrix: pd.DataFrame, baseline_weights: pd.Series, criteria: list[dict], alternatives: list[dict], delta: float=0.10):
    if not 0 < delta < 1:
        raise ValueError("Perubahan sensitivitas harus di antara 0 dan 1.")
    codes=[x["code"] for x in criteria]
    baseline=baseline_weights.reindex(codes).astype(float)
    baseline=baseline/baseline.sum()
    base=calculate_topsis(matrix,baseline,criteria,alternatives)["results"]
    base_rank=base.set_index("Kode Alternatif")["Peringkat"]
    base_pref=base.set_index("Kode Alternatif")["Nilai Preferensi"]
    winner=base.iloc[0]["Kode Alternatif"]
    alt_codes=[x["code"] for x in alternatives]
    rows=[]
    for code in codes:
        for direction,mult in [("Naik",1+delta),("Turun",1-delta)]:
            trial=baseline.copy(); trial.loc[code]*=mult; trial/=trial.sum()
            result=calculate_topsis(matrix,trial,criteria,alternatives)["results"].set_index("Kode Alternatif")
            ranks=result["Peringkat"].reindex(alt_codes)
            pref=result["Nilai Preferensi"].reindex(alt_codes)
            rho=base_rank.reindex(alt_codes).corr(ranks,method="spearman")
            rows.append({"Kriteria Diubah":code,"Skenario":f"{direction} {delta:.0%}","Bobot Awal":float(baseline[code]),"Bobot Skenario":float(trial[code]),**{f"Peringkat {a}":int(ranks[a]) for a in alt_codes},"Prioritas 1":result.sort_values("Peringkat").iloc[0].name,"Pemenang Tetap":bool(result.sort_values("Peringkat").iloc[0].name==winner),"Korelasi Spearman":float(rho) if pd.notna(rho) else None,"Perubahan Preferensi Maksimum":float((pref-base_pref.reindex(alt_codes)).abs().max())})
    detail=pd.DataFrame(rows)
    summary=pd.DataFrame([{"Jumlah Skenario":len(detail),"Skenario Pemenang Tetap":int(detail["Pemenang Tetap"].sum()),"Persentase Pemenang Tetap":float(detail["Pemenang Tetap"].mean()*100),"Rata-rata Korelasi Spearman":float(detail["Korelasi Spearman"].mean()),"Korelasi Spearman Minimum":float(detail["Korelasi Spearman"].min())}])
    return summary,detail
