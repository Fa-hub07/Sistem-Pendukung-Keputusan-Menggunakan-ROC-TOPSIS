"""SQLite: data responden, konfigurasi SPK, dan log audit."""
from __future__ import annotations
import json
import sqlite3
from pathlib import Path
from typing import Literal
import pandas as pd
from core.criteria import default_config

ROOT=Path(__file__).resolve().parents[1]
DATA_DIR=ROOT/"data"
DB_PATH=DATA_DIR/"roc_topsis.db"


def connect():
    DATA_DIR.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(DB_PATH,timeout=30)
    conn.row_factory=sqlite3.Row
    return conn


def _create_schema(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS respondents (
        respondent_id TEXT PRIMARY KEY,
        alternative TEXT NOT NULL,
        scores_json TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS app_settings (
        setting_key TEXT PRIMARY KEY,
        setting_value TEXT NOT NULL,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS audit_logs (
        audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
        method TEXT NOT NULL,
        snapshot_json TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")


def init_db():
    with connect() as conn:
        existing=conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='respondents'").fetchone()
        if existing:
            cols={r[1] for r in conn.execute("PRAGMA table_info(respondents)").fetchall()}
            if "scores_json" not in cols:
                legacy_rows=conn.execute("SELECT * FROM respondents").fetchall()
                conn.execute("ALTER TABLE respondents RENAME TO respondents_legacy_v2")
                _create_schema(conn)
                legacy_cols={r[1] for r in conn.execute("PRAGMA table_info(respondents_legacy_v2)").fetchall()}
                for row in legacy_rows:
                    d=dict(row)
                    rid=str(d.get("respondent_id") or d.get("ID_Responden") or "").strip()
                    alt=str(d.get("alternative") or d.get("Alternatif") or "").strip()
                    scores={f"C{i}":d.get(f"C{i}") for i in range(1,19) if f"C{i}" in legacy_cols and d.get(f"C{i}") is not None}
                    if rid and alt:
                        conn.execute("INSERT OR REPLACE INTO respondents(respondent_id,alternative,scores_json,created_at,updated_at) VALUES(?,?,?,?,?)",(rid,alt,json.dumps(scores),d.get("created_at") or "CURRENT_TIMESTAMP",d.get("updated_at") or "CURRENT_TIMESTAMP"))
        _create_schema(conn)
        row=conn.execute("SELECT setting_value FROM app_settings WHERE setting_key='spk_config'").fetchone()
        if not row:
            conn.execute("INSERT INTO app_settings(setting_key,setting_value) VALUES('spk_config',?)",(json.dumps(default_config(),ensure_ascii=False),))
        conn.commit()


def load_config():
    init_db()
    with connect() as conn:
        row=conn.execute("SELECT setting_value FROM app_settings WHERE setting_key='spk_config'").fetchone()
    try:
        data=json.loads(row[0]) if row else default_config()
    except Exception:
        data=default_config()
    base=default_config()
    for key,value in base.items():
        data.setdefault(key,value)
    data["criteria"] = [{**item, "attribute": item.get("attribute", "BENEFIT")} for item in data["criteria"]]
    codes=[x["code"] for x in data["criteria"]]
    order=[c for c in data.get("roc_order",[]) if c in codes]
    data["roc_order"]=order+[c for c in codes if c not in order]
    manual=data.get("manual_weights",{})
    data["manual_weights"]={c:float(manual.get(c,1.0)) for c in codes}
    return data


def save_config(config:dict):
    init_db()
    payload=json.dumps(config,ensure_ascii=False)
    with connect() as conn:
        conn.execute("INSERT INTO app_settings(setting_key,setting_value,updated_at) VALUES('spk_config',?,CURRENT_TIMESTAMP) ON CONFLICT(setting_key) DO UPDATE SET setting_value=excluded.setting_value,updated_at=CURRENT_TIMESTAMP",(payload,))
        conn.commit()


def load_responses(criteria:list[dict]):
    init_db(); codes=[x["code"] for x in criteria]
    with connect() as conn:
        rows=conn.execute("SELECT respondent_id,alternative,scores_json FROM respondents ORDER BY created_at,respondent_id").fetchall()
    data=[]
    for row in rows:
        try: scores=json.loads(row["scores_json"] or "{}")
        except Exception: scores={}
        item={"ID_Responden":row["respondent_id"],"Alternatif":row["alternative"]}
        item.update({c:scores.get(c) for c in codes})
        data.append(item)
    return pd.DataFrame(data,columns=["ID_Responden","Alternatif",*codes])


def save_responses(data:pd.DataFrame,criteria:list[dict],mode:Literal["replace","upsert"]="replace"):
    init_db(); codes=[x["code"] for x in criteria]
    required=["ID_Responden","Alternatif",*codes]
    missing=set(required)-set(data.columns)
    if missing: raise ValueError("Data belum lengkap: "+", ".join(sorted(missing)))
    rows=[]
    for _,r in data[required].iterrows():
        scores={c:(None if pd.isna(r[c]) else float(r[c])) for c in codes}
        rows.append((str(r["ID_Responden"]).strip(),str(r["Alternatif"]).strip(),json.dumps(scores,ensure_ascii=False)))
    sql="INSERT INTO respondents(respondent_id,alternative,scores_json) VALUES(?,?,?) ON CONFLICT(respondent_id) DO UPDATE SET alternative=excluded.alternative,scores_json=excluded.scores_json,updated_at=CURRENT_TIMESTAMP"
    with connect() as conn:
        if mode=="replace": conn.execute("DELETE FROM respondents")
        elif mode!="upsert": raise ValueError("Mode penyimpanan tidak dikenal.")
        conn.executemany(sql,rows); conn.commit()
    return len(rows)


def clear_responses():
    with connect() as conn:
        conn.execute("DELETE FROM respondents"); conn.commit()


def _df_json(df:pd.DataFrame):
    return df.to_json(orient="split",force_ascii=False,double_precision=12)


def make_snapshot(responses,matrix,counts,method,weight_table,analysis,criteria,alternatives):
    return {
        "method":method,"criteria":criteria,"alternatives":alternatives,
        "responses":_df_json(responses),"matrix":_df_json(matrix),"counts":_df_json(counts),
        "weight_table":_df_json(weight_table),"decision_matrix":_df_json(analysis["decision_matrix"]),
        "normalized_matrix":_df_json(analysis["normalized_matrix"]),
        "weighted_normalized_matrix":_df_json(analysis["weighted_normalized_matrix"]),
        "ideal_solutions":_df_json(analysis["ideal_solutions"]),
        "distance_table":_df_json(analysis["distance_table"]),"results":_df_json(analysis["results"]),
    }


def save_audit_log(method:str,snapshot:dict):
    payload=json.dumps(snapshot,ensure_ascii=False)
    with connect() as conn:
        cur=conn.execute("INSERT INTO audit_logs(method,snapshot_json) VALUES(?,?)",(method,payload))
        new_id=cur.lastrowid
        conn.execute("DELETE FROM audit_logs WHERE audit_id NOT IN (SELECT audit_id FROM audit_logs ORDER BY audit_id DESC LIMIT 5)")
        conn.commit()
    return int(new_id)


def load_audit_logs():
    with connect() as conn:
        rows=conn.execute("SELECT audit_id,method,created_at,snapshot_json FROM audit_logs ORDER BY audit_id DESC LIMIT 5").fetchall()
    return [dict(x) for x in rows]


def delete_audit_log(audit_id:int):
    with connect() as conn:
        conn.execute("DELETE FROM audit_logs WHERE audit_id=?",(int(audit_id),)); conn.commit()


def clear_audit_logs():
    with connect() as conn:
        conn.execute("DELETE FROM audit_logs"); conn.commit()


def rename_alternative_data(rename_map:dict[str,str]):
    """Perbarui nama alternatif pada data responden jika nama alternatif aktif diganti."""
    if not rename_map:
        return
    with connect() as conn:
        for old,new in rename_map.items():
            conn.execute("UPDATE respondents SET alternative=?, updated_at=CURRENT_TIMESTAMP WHERE alternative=?",(new,old))
        conn.commit()
