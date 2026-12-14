import json
import sqlite3
import pandas as pd
import database.db as db
from core.criteria import default_config


def test_db_save_load_and_audit_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(db,"DATA_DIR",tmp_path)
    monkeypatch.setattr(db,"DB_PATH",tmp_path/"test.db")
    cfg=default_config()
    db.init_db()
    row={"ID_Responden":"R1","Alternatif":cfg["alternatives"][0]["name"]}
    row.update({x["code"]:3 for x in cfg["criteria"]})
    df=pd.DataFrame([row])
    assert db.save_responses(df,cfg["criteria"],"upsert")==1
    loaded=db.load_responses(cfg["criteria"])
    assert len(loaded)==1 and loaded.iloc[0]["C1"]==3
    for i in range(7):
        db.save_audit_log("ROC",{"seq":i})
    logs=db.load_audit_logs()
    assert len(logs)==5
    assert json.loads(logs[0]["snapshot_json"])["seq"]==6


def test_migrate_legacy_v20_database(tmp_path, monkeypatch):
    monkeypatch.setattr(db,"DATA_DIR",tmp_path)
    monkeypatch.setattr(db,"DB_PATH",tmp_path/"legacy.db")
    cols=", ".join(f'C{i} REAL NULL' for i in range(1,19))
    conn=sqlite3.connect(db.DB_PATH)
    conn.execute(f"CREATE TABLE respondents(respondent_id TEXT PRIMARY KEY, alternative TEXT NOT NULL, {cols}, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
    vals=["R-OLD","Kawasan Kambang Iwak"]+[float(i%5+1) for i in range(18)]
    conn.execute(f"INSERT INTO respondents(respondent_id,alternative,{','.join(f'C{i}' for i in range(1,19))}) VALUES({','.join('?' for _ in vals)})",vals)
    conn.commit(); conn.close()
    db.init_db()
    cfg=default_config()
    loaded=db.load_responses(cfg["criteria"])
    assert len(loaded)==1
    assert loaded.iloc[0]["ID_Responden"]=="R-OLD"
    assert loaded.iloc[0]["C1"]==1.0
    assert loaded.iloc[0]["C18"]==3.0
