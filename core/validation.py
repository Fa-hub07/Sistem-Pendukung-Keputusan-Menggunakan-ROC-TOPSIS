"""Validasi dataset responden berdasarkan master alternatif dan kriteria aktif."""
from __future__ import annotations
import re
import pandas as pd

MISSING_TOKENS={"","na","n/a","nan","td","tidak dapat menilai","tidak tahu","-","n/a"}


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).strip().lower())


def validate_dataset(data: pd.DataFrame, criteria: list[dict], alternatives: list[dict]):
    errors=[]; warnings=[]
    codes=[x["code"] for x in criteria]
    names={x["name"].strip().casefold():x["name"] for x in alternatives}
    code_to_name={x["code"].upper():x["name"] for x in alternatives}
    aliases={_norm_key("ID_Responden"):"ID_Responden",_norm_key("ID"):"ID_Responden",_norm_key("Alternatif"):"Alternatif",_norm_key("Lokasi"):"Alternatif",_norm_key("Kawasan"):"Alternatif"}
    for code in codes: aliases[_norm_key(code)]=code
    if data is None or data.empty:
        return pd.DataFrame(columns=["ID_Responden","Alternatif",*codes]),["Dataset kosong."],warnings
    df=data.copy()
    cols=[]
    for col in df.columns:
        key=_norm_key(col)
        cols.append(aliases.get(key,str(col).strip()))
    df.columns=cols
    if len(set(df.columns))!=len(df.columns): errors.append("Terdapat nama kolom duplikat setelah normalisasi.")
    required=["ID_Responden","Alternatif",*codes]
    missing=[x for x in required if x not in df.columns]
    if missing:
        return pd.DataFrame(columns=required),["Kolom wajib belum tersedia: "+", ".join(missing)],warnings
    df=df[required].copy()
    df["ID_Responden"]=df["ID_Responden"].astype("string").str.strip()
    if df["ID_Responden"].isna().any() or df["ID_Responden"].eq("").any(): errors.append("ID_Responden wajib diisi pada setiap baris.")
    if df["ID_Responden"].duplicated().any(): errors.append("ID responden duplikat ditemukan di dalam file input.")
    normalized_alt=[]
    for value in df["Alternatif"]:
        if pd.isna(value): normalized_alt.append(None); continue
        raw=str(value).strip()
        key=raw.upper()
        if key in code_to_name: normalized_alt.append(code_to_name[key])
        else: normalized_alt.append(names.get(raw.casefold()))
    df["Alternatif"]=normalized_alt
    if df["Alternatif"].isna().any(): errors.append("Ada alternatif kosong/tidak dikenali. Gunakan kode atau nama alternatif aktif.")
    missing_count=0; bad=[]
    for code in codes:
        raw=df[code]; text=raw.astype("string").str.strip()
        miss=text.isna() | text.str.casefold().isin(MISSING_TOKENS)
        num=pd.to_numeric(raw.where(~miss),errors="coerce")
        invalid=(~miss)&num.isna()
        nonint=num.notna()&((num-num.round()).abs()>1e-9)
        out=num.notna()&(~num.between(1,5))
        for mask in [invalid,nonint,out]:
            if mask.any(): bad.extend([f"{code}={v}" for v in raw[mask].astype(str).unique().tolist()[:2]])
        missing_count+=int(num.isna().sum()); df[code]=num.astype(float)
    if bad: errors.append("Skor harus bilangan bulat 1–5 atau kosong/TD. Contoh: "+", ".join(bad[:12]))
    if df[codes].isna().all(axis=1).any(): errors.append(f"Ada {int(df[codes].isna().all(axis=1).sum())} responden tanpa satu pun skor valid.")
    if missing_count: warnings.append(f"Ada {missing_count} jawaban kosong/TD; jawaban tersebut tidak diperlakukan sebagai skor 0.")
    if not errors: df=df.reset_index(drop=True)
    return df,errors,warnings
