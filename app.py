from __future__ import annotations

from io import StringIO
from pathlib import Path
import json
import re
import hashlib

import pandas as pd
import plotly.express as px
import streamlit as st

from core.aggregation import aggregate_mean, valid_response_counts
from core.sample_size import lemeshow_sample_size
from core.reporting import make_report, index_column
from core.sensitivity import run_sensitivity
from core.topsis import calculate_topsis
from core.validation import validate_dataset
from core.weighting import calculate_roc_weights, default_rank_map, normalize_manual_weights, weights_series
from database.db import (
    init_db, load_config, save_config, load_responses, save_responses, clear_responses,
    save_audit_log, load_audit_logs, delete_audit_log, clear_audit_logs, make_snapshot,
)


st.set_page_config(
    page_title="SPK ROC-TOPSIS | Palembang",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');
:root {
  --ink:#172d3b; --muted:#667987; --teal:#087f78; --teal-dark:#06645f;
  --teal-soft:#e8f5f3; --line:#e5edf0; --canvas:#f5f8fa; --white:#ffffff;
  --gold:#e3b45b; --shadow:0 10px 28px rgba(23,45,59,.055);
}
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
[data-testid="stAppViewContainer"] {background:var(--canvas);}
[data-testid="stHeader"] {background:rgba(245,248,250,.94);}
.block-container {max-width:1500px;padding-top:2.0rem;padding-bottom:3rem;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#102b38 0%,#173d49 100%);border-right:1px solid rgba(255,255,255,.08);}
[data-testid="stSidebar"] * {color:#edf6f7 !important;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#b9cbd1 !important;}
[data-testid="stSidebar"] hr {border-color:rgba(255,255,255,.15);}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:7px 10px;border-radius:9px;margin:2px 0;transition:all .15s ease;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:rgba(255,255,255,.09);}
[data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"] {background:rgba(31,171,157,.19);border:1px solid rgba(110,224,211,.20);}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color:#a9bdc5 !important;}
.hero {background:linear-gradient(115deg,#123a47 0%,#0b7772 100%);border-radius:18px;padding:25px 29px;margin:0 0 24px 0;box-shadow:var(--shadow);position:relative;overflow:hidden;}
.hero:after {content:'';position:absolute;width:260px;height:260px;border-radius:50%;border:1px solid rgba(255,255,255,.13);right:-60px;top:-130px;box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025);}
.hero-kicker {font-size:.72rem;letter-spacing:.13em;text-transform:uppercase;color:#a9e4de;font-weight:700;margin-bottom:7px;}
.hero-title {font-family:'Plus Jakarta Sans',sans-serif;font-size:1.65rem;line-height:1.28;font-weight:800;color:#fff;margin:0 0 7px 0;}
.hero-subtitle {font-size:.94rem;line-height:1.55;color:#d5e9e9;margin:0;max-width:1000px;}
.section-heading {font-family:'Plus Jakarta Sans',sans-serif;color:var(--ink);font-weight:700;font-size:1.12rem;margin:1.1rem 0 .55rem 0;}
.eyebrow {font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;color:var(--teal);font-weight:700;}
.helper {color:var(--muted);font-size:.88rem;line-height:1.6;}
.info-card {background:#fff;border:1px solid var(--line);border-radius:14px;padding:16px 18px;box-shadow:0 4px 14px rgba(23,45,59,.025);}
[data-testid="stMetric"] {background:#fff;border:1px solid var(--line);border-radius:14px;padding:15px 17px;box-shadow:0 4px 14px rgba(23,45,59,.025);}
[data-testid="stMetricLabel"] {color:var(--muted) !important;font-weight:600;}
[data-testid="stMetricValue"] {color:var(--ink) !important;font-family:'Plus Jakarta Sans',sans-serif;}
.stButton>button,.stDownloadButton>button {border-radius:10px;border:1px solid #cbdcdd;font-weight:600;min-height:2.55rem;transition:all .15s ease;}
.stButton>button[kind="primary"] {background:var(--teal);border-color:var(--teal);color:#fff;}
.stButton>button[kind="primary"]:hover {background:var(--teal-dark);border-color:var(--teal-dark);}
.stDownloadButton>button:hover,.stButton>button:hover {border-color:var(--teal);color:var(--teal-dark);}
[data-testid="stTabs"] button {font-weight:600;color:#607583;}
[data-testid="stTabs"] button[aria-selected="true"] {color:var(--teal) !important;}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {background:var(--teal) !important;}
[data-testid="stDataFrame"] {border:1px solid var(--line);border-radius:12px;overflow:hidden;}
[data-testid="stAlert"] {border-radius:12px;}
[data-testid="stExpander"] {background:#fff;border:1px solid var(--line);border-radius:12px;}
[data-testid="stForm"] {background:#fff;border:1px solid var(--line);border-radius:14px;padding:16px;}
code {color:#087f78;background:#eef7f6;border-radius:5px;padding:2px 5px;}
small, .muted {color:var(--muted);}
@media (max-width: 768px) {.block-container{padding:1rem 1rem 2rem}.hero{padding:20px}.hero-title{font-size:1.3rem}}
</style>
""", unsafe_allow_html=True)

init_db()


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">Sistem Pendukung Keputusan · Kota Palembang</div>'
        f'<div class="hero-title">{title}</div><p class="hero-subtitle">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def section(title: str, helper: str | None = None) -> None:
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    if helper:
        st.markdown(f'<div class="helper">{helper}</div>', unsafe_allow_html=True)


def get_cfg() -> dict:
    return load_config()


def get_responses(cfg: dict) -> pd.DataFrame:
    data = load_responses(cfg["criteria"])
    active_names = {x["name"] for x in cfg["alternatives"]}
    # Data dari alternatif yang telah dikeluarkan dari master disimpan di database
    return data[data["Alternatif"].isin(active_names)].reset_index(drop=True)


def current_weights(cfg: dict):
    criteria = cfg["criteria"]
    method = cfg.get("weight_method", "ROC")
    if method == "ROC":
        rank_map = default_rank_map(criteria, cfg.get("roc_order", []))
        table = calculate_roc_weights(rank_map, criteria)
    else:
        table = normalize_manual_weights(cfg.get("manual_weights", {}), criteria)
    return method, weights_series(table, criteria), table


def build_context(responses: pd.DataFrame, cfg: dict):
    matrix = aggregate_mean(responses, cfg["criteria"], cfg["alternatives"])
    counts = valid_response_counts(responses, cfg["criteria"], cfg["alternatives"])
    method, weights, weight_table = current_weights(cfg)
    analysis = calculate_topsis(matrix, weights, cfg["criteria"], cfg["alternatives"])
    return matrix, counts, method, weights, weight_table, analysis


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin-1")
    if suffix in {".xlsx", ".xlsm"}:
        return pd.read_excel(uploaded_file, sheet_name=0)
    raise ValueError("Gunakan file CSV atau XLSX.")


def template_bytes(cfg: dict) -> bytes:
    columns = ["ID_Responden", "Alternatif", *[x["code"] for x in cfg["criteria"]]]
    return pd.DataFrame(columns=columns).to_csv(index=False).encode("utf-8-sig")


def make_snapshot_from_context(responses, matrix, counts, method, weight_table, analysis, cfg):
    return make_snapshot(responses, matrix, counts, method, weight_table, analysis, cfg["criteria"], cfg["alternatives"])


def validate_master(cfg: dict) -> tuple[bool, str]:
    criteria = cfg.get("criteria", []); alternatives = cfg.get("alternatives", [])
    if len(criteria) < 1: return False, "Minimal harus ada satu kriteria aktif."
    if len(alternatives) < 2: return False, "Minimal harus ada dua alternatif untuk pemeringkatan TOPSIS."
    cc = [x.get("code", "").strip().upper() for x in criteria]
    ac = [x.get("code", "").strip().upper() for x in alternatives]
    if len(set(cc)) != len(cc) or any(not re.fullmatch(r"C\d+", x) for x in cc): return False, "Kode kriteria harus unik dengan format C1, C2, dan seterusnya."
    if len(set(ac)) != len(ac) or any(not re.fullmatch(r"A\d+", x) for x in ac): return False, "Kode alternatif harus unik dengan format A1, A2, dan seterusnya."
    if any(not str(x.get("name", "")).strip() for x in criteria+alternatives): return False, "Nama kriteria dan alternatif wajib diisi."
    if any(x.get("aspect") not in {"Keamanan","Kenyamanan"} for x in criteria): return False, "Aspek kriteria hanya boleh Keamanan atau Kenyamanan."
    if any(x.get("attribute", "BENEFIT") not in {"BENEFIT","COST"} for x in criteria): return False, "Atribut TOPSIS hanya boleh BENEFIT atau COST."
    if len({x["name"].casefold() for x in alternatives}) != len(alternatives): return False, "Nama alternatif tidak boleh duplikat."
    if len({x["name"].casefold() for x in criteria}) != len(criteria): return False, "Nama kriteria tidak boleh duplikat."
    return True, "Valid"


# Sidebar navigation
cfg = get_cfg()
CFG_REV = hashlib.md5(json.dumps(cfg, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:10]
PAGES = [
    "Dashboard", "Data Alternatif & Kriteria", "Data Responden", "Konfigurasi SPK",
    "Perhitungan TOPSIS", "Analisis Kawasan", "Analisis Sensitivitas", "Laporan & Ekspor", "Panduan Penggunaan",
]
with st.sidebar:
    st.markdown("<div style='font-family:Plus Jakarta Sans;font-size:1.18rem;font-weight:800;color:white;padding:.25rem 0 .15rem'>🛡️ SPK ROC-TOPSIS</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:.82rem;line-height:1.55;color:#b9cbd1'>Penilaian keamanan dan kenyamanan kawasan publik di Kota Palembang</div>", unsafe_allow_html=True)
    st.divider()
    page = st.radio("Navigasi", PAGES, key="selected_page", label_visibility="collapsed")
    st.divider()
    st.markdown(f"<div style='display:flex;align-items:center;font-size:.78rem;line-height:1.5;color:#b9cbd1'><div style='flex:1;padding-right:12px'>Pembobotan aktif<br><b style='color:white'>{cfg.get('weight_method','ROC')}</b></div><div style='flex:1;padding-left:12px;border-left:1px solid rgba(185,203,209,.3)'>Perangkingan<br><b style='color:white'>TOPSIS</b></div></div>", unsafe_allow_html=True)


# -------------------------------- DASHBOARD --------------------------------
if page == "Dashboard":
    page_header("Sistem Pendukung Keputusan ROC-TOPSIS", "Penentuan prioritas penanganan gangguan keamanan dan kenyamanan pada kawasan keramaian publik di Kota Palembang.")
    responses = get_responses(cfg)
    method = cfg.get("weight_method", "ROC")
    a,b,c,d = st.columns(4)
    a.metric("Kawasan Penilaian", len(cfg["alternatives"]))
    b.metric("Kriteria Aktif", len(cfg["criteria"]))
    c.metric("Responden Tersimpan", len(responses))
    d.metric("Pembobotan Aktif", method)
    section("Ringkasan sistem", "Aplikasi menggabungkan penilaian pengunjung dan bobot kepentingan kriteria untuk mendukung pemeringkatan kebutuhan penanganan kawasan.")
    left,right = st.columns([1.35,1])
    with left:
        st.markdown('<div class="info-card"><div class="eyebrow">Alur pengolahan</div><p style="color:#183846;font-weight:700;margin:.55rem 0 .3rem">Data pengunjung → Agregasi Mean → Matriks Keputusan</p><p style="color:#71838e;margin:0">Penilaian ahli → ROC / bobot manual → TOPSIS → prioritas penanganan.</p></div>',unsafe_allow_html=True)
    with right:
        st.markdown('<div class="info-card"><div class="eyebrow">Interpretasi skor Kuesioner</div><p style="color:#183846;font-weight:700;margin:.55rem 0 .3rem">1 = masalah rendah (tidak pernah terjadi) </br> 5 = masalah tinggi (sangat sering terjadi)</p><p style="color:#71838e;margin:0"></p></div>',unsafe_allow_html=True)
    if responses.empty:
        st.info("Belum ada data pengunjung. Mulai dari menu Data Responden untuk menghitung kebutuhan sampel dan memasukkan hasil kuesioner.")
    else:
        try:
            matrix,counts,method,weights,wt,analysis = build_context(responses,cfg)
            section("Prioritas penanganan terkini")
            st.dataframe(analysis["results"].style.format({"D+":"{:.5f}","D-":"{:.5f}","Nilai Preferensi":"{:.5f}"}),use_container_width=True,hide_index=True)
            fig=px.bar(analysis["results"].sort_values("Nilai Preferensi"),x="Nilai Preferensi",y="Alternatif",orientation="h",text="Nilai Preferensi",color="Nilai Preferensi",color_continuous_scale=["#cfe8e5","#087f78"])
            fig.update_traces(texttemplate="%{text:.4f}",textposition="outside")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(l=10,r=45,t=25,b=10),coloraxis_showscale=False)
            st.plotly_chart(fig,use_container_width=True)
        except ValueError as e:
            st.warning(f"Data belum dapat dihitung: {e}")

# -------------------------- DATA ALTERNATIF & KRITERIA --------------------------
elif page == "Data Alternatif & Kriteria":
    page_header("Data Alternatif & Kriteria", "Master data yang sedang aktif dan akan digunakan pada agregasi, pembobotan, serta TOPSIS.")
    st.info("Penambahan, perubahan, dan penghapusan master data dilakukan melalui menu Konfigurasi SPK atau tombol dibawah.")
    section("Alternatif kawasan")
    alt_df=pd.DataFrame(cfg["alternatives"]).rename(columns={"code":"Kode","name":"Nama Alternatif"})
    st.dataframe(alt_df,use_container_width=True,hide_index=True)
    section("Kriteria penilaian")
    crit_df=pd.DataFrame(cfg["criteria"]).rename(columns={"code":"Kode","name":"Nama Kriteria","aspect":"Aspek","description":"Keterangan","attribute":"Atribut TOPSIS"})
    if "Atribut TOPSIS" not in crit_df: crit_df["Atribut TOPSIS"]="BENEFIT"
    st.dataframe(crit_df,use_container_width=True,hide_index=True)
    c1,c2=st.columns(2)
    c1.metric("Jumlah alternatif",len(cfg["alternatives"]))
    c2.metric("Jumlah kriteria",len(cfg["criteria"]))
    
    def navigate_to_config():
        st.session_state["selected_page"] = "Konfigurasi SPK"
    
    st.button(
    "⚙️ Kelola master data di Konfigurasi SPK",
    type="primary",
    on_click=navigate_to_config
)
    

# -------------------------------- DATA RESPONDEN --------------------------------
elif page == "Data Responden":
    page_header("Data Responden", "Hitung kebutuhan sampel, masukkan penilaian secara manual, atau unggah data kuesioner dari CSV/Excel.")
    responses=get_responses(cfg)
    section("Kalkulator ukuran sampel Lemeshow", "Kalkulaktor ini digunakan untuk menentukan jumlah sampel data yang digunakan ketika total populasi tidak diketahui.")
    with st.container(border=True):
        x1,x2,x3=st.columns(3)
        with x1: confidence=st.selectbox("Tingkat kepercayaan",[90,95,99],index=1,format_func=lambda x:f"{x}%",key="ds_confidence")
        with x2: p=st.number_input("Proporsi populasi (P)",min_value=0.01,max_value=0.99,value=0.50,step=0.05,format="%.2f",key="ds_p")
        with x3: margin=st.select_slider("Margin of error",options=[0.05,0.06,0.07,0.08,0.09,0.10,0.12,0.15,0.20],value=0.10,format_func=lambda x:f"{x:.0%}",key="ds_margin")
        sample=lemeshow_sample_size(confidence=int(confidence),p=float(p),margin_error=float(margin),n_alternatives=len(cfg["alternatives"]))
        m1,m2,m3,m4=st.columns(4)
        m1.metric("Nilai Z",f"{sample['z']:.4f}")
        m2.metric("n sebelum pembulatan",f"{sample['n_raw']:.2f}")
        m3.metric("Sampel minimum",f"{sample['n_min']}")
        m4.metric("Alokasi sama rata",f"{sample['allocated']}")
        st.caption("n dibulatkan ke atas. Kuota per kawasan juga dibulatkan ke atas sehingga total alokasi dapat sedikit lebih besar dari sampel minimum.")
        st.markdown("**Rumus Lemeshow**:")
        st.latex(r"n=\frac{Z^2\times P\times(1-P)}{d^2}")
        st.markdown("**Keterangan simbol:**")
        st.markdown("""
        - $n$: jumlah sampel minimum yang dibutuhkan.
        - $Z$: skor standar distribusi normal sesuai tingkat kepercayaan (misalnya $1,96$ untuk tingkat kepercayaan $95\%$).
        - $P$: estimasi proporsi populasi (umumnya digunakan $0,5$ jika proporsi tidak diketahui).
        - $d$: tingkat kesalahan (*margin of error*) atau presisi yang ditoleransi.
        """)
        st.caption("Jumlah data pada setiap alternatif tidak harus sama rata")
        current_counts=responses.groupby("Alternatif").size().to_dict() if not responses.empty else {}
        alloc=pd.DataFrame([{"Kode":a["code"],"Alternatif":a["name"],"Kuota Responden":sample["per_site"],"Tersimpan":int(current_counts.get(a["name"],0)),"Kekurangan Kuota":max(0,sample["per_site"]-int(current_counts.get(a["name"],0)))} for a in cfg["alternatives"]])
        st.dataframe(alloc,use_container_width=True,hide_index=True)
        if not responses.empty and len(responses)<sample["n_min"]:
            st.warning(f"Data saat ini berjumlah {len(responses)} responden, masih di bawah sampel minimum {sample['n_min']} berdasarkan parameter yang dipilih.")
        elif not responses.empty and int(alloc["Kekurangan Kuota"].sum())>0:
            st.warning("Jumlah responden total sudah memenuhi minimum, tetapi ada alternatif yang belum mencapai alokasi sama rata.")
        if confidence==95 and abs(p-.5)<1e-9 and abs(margin-.10)<1e-9:
            st.caption("Contoh parameter 95%, P=0,50, dan margin 10%: n ≈ 96,04; minimum 97.")

    section("Input Data Kuesioner", "Pilih input manual per responden atau unggah file. Semua jawaban harus mengikuti skala 1–5. TD berarti tidak dapat menilai dan tidak dihitung sebagai skor.")
    tab_manual,tab_upload=st.tabs(["✍️ Input Manual","📁 Upload CSV / Excel"])
    with tab_manual:
        manual_tab1,manual_tab2=st.tabs(["Satu responden","Input melalui tabel"])
        with manual_tab1:
            with st.form("manual_single_form",clear_on_submit=True):
                id_col,alt_col=st.columns([1,2])
                with id_col: respondent_id=st.text_input("ID Responden",placeholder="R001")
                with alt_col: alt_choice=st.selectbox("Kawasan yang dinilai",cfg["alternatives"],format_func=lambda x:f"{x['code']} · {x['name']}")
                score_values={}
                for aspect in ["Keamanan","Kenyamanan"]:
                    st.markdown(f"**Aspek {aspect}**")
                    aspect_criteria=[x for x in cfg["criteria"] if x["aspect"]==aspect]
                    cols=st.columns(3)
                    for idx,item in enumerate(aspect_criteria):
                        with cols[idx%3]:
                            options=["TD",1,2,3,4,5]
                            value=st.selectbox(f"{item['code']} · {item['name']}",options,key=f"manual_score_{item['code']}",format_func=lambda v:"TD · Tidak dapat menilai" if v=="TD" else f"{v} · "+["Masalah sangat rendah","Masalah rendah","Masalah sedang","Masalah tinggi","Masalah sangat tinggi"][int(v)-1])
                            score_values[item["code"]]=None if value=="TD" else int(value)
                submitted=st.form_submit_button("Simpan responden",type="primary",use_container_width=True)
            if submitted:
                record={"ID_Responden":respondent_id,"Alternatif":alt_choice["name"],**score_values}
                clean,errors,warnings=validate_dataset(pd.DataFrame([record]),cfg["criteria"],cfg["alternatives"])
                if errors:
                    for err in errors: st.error(err)
                else:
                    try:
                        saved=save_responses(clean,cfg["criteria"],mode="upsert")
                        for warning in warnings: st.warning(warning)
                        st.success(f"Data responden {respondent_id} berhasil disimpan/diperbarui.")
                        st.rerun()
                    except Exception as e: st.error(f"Gagal menyimpan data: {e}")
        with manual_tab2:
            st.caption("Isi satu baris untuk satu responden. Tambahkan baris menggunakan tombol + pada tabel. Kolom skor menerima angka 1–5; kosongkan bila tidak dapat menilai.")
            columns=["ID_Responden","Alternatif",*[x["code"] for x in cfg["criteria"]]]
            starter=pd.DataFrame([["",cfg["alternatives"][0]["name"],*[None for _ in cfg["criteria"]]]],columns=columns)
            edited=st.data_editor(starter,num_rows="dynamic",use_container_width=True,hide_index=True,key=f"manual_multi_editor_{CFG_REV}",column_config={"Alternatif":st.column_config.SelectboxColumn("Alternatif",options=[a["name"] for a in cfg["alternatives"]],required=True),**{x["code"]:st.column_config.NumberColumn(x["code"],min_value=1,max_value=5,step=1,format="%d") for x in cfg["criteria"]}})
            if st.button("Validasi & simpan tabel responden",type="primary",key="save_manual_table"):
                nonempty=edited["ID_Responden"].astype("string").fillna("").str.strip().ne("")
                raw=edited.loc[nonempty].copy()
                clean,errors,warnings=validate_dataset(raw,cfg["criteria"],cfg["alternatives"])
                if errors:
                    for err in errors: st.error(err)
                elif clean.empty: st.warning("Belum ada baris responden yang diisi.")
                else:
                    saved=save_responses(clean,cfg["criteria"],mode="upsert")
                    for warning in warnings: st.warning(warning)
                    st.success(f"{saved} baris responden berhasil disimpan/diperbarui."); st.rerun()
    with tab_upload:
        st.download_button("⬇️ Unduh template kuesioner (CSV)",template_bytes(cfg),"template_kuesioner_roc_topsis.csv","text/csv")
        st.markdown("Format wajib: `ID_Responden`, `Alternatif`, lalu kode kriteria aktif. Skor harus bilangan bulat 1–5. Sel kosong, TD, atau Tidak Dapat Menilai dianggap data tidak tersedia, bukan skor 0.")
        uploaded=st.file_uploader("Pilih file data responden",type=["csv","xlsx","xlsm"],key="respondent_upload")
        if uploaded is not None:
            try:
                raw=read_uploaded_file(uploaded)
                clean,errors,warnings=validate_dataset(raw,cfg["criteria"],cfg["alternatives"])
                st.markdown("**Pratinjau file**")
                st.dataframe(raw.head(10),use_container_width=True,hide_index=True)
                if errors:
                    for e in errors: st.error(e)
                else:
                    st.success(f"Validasi berhasil: {len(clean)} responden siap disimpan.")
                    for w in warnings: st.warning(w)
                    mode=st.radio("Cara penyimpanan",["Tambahkan/perbarui berdasarkan ID","Ganti seluruh data tersimpan"],horizontal=True,key="upload_mode")
                    if st.button("Simpan data dari file",type="primary"):
                        n=save_responses(clean,cfg["criteria"],mode="upsert" if mode.startswith("Tambahkan") else "replace")
                        st.success(f"{n} baris berhasil disimpan."); st.rerun()
            except Exception as e: st.error(f"File tidak dapat dibaca: {e}")

    st.divider()
    section("Data responden tersimpan")
    responses=get_responses(cfg)
    if responses.empty:
        st.info("Belum ada responden tersimpan dalam database.")
    else:
        ncol1,ncol2=st.columns([1,2])
        ncol1.metric("Jumlah responden",len(responses))
        names=[x["name"] for x in cfg["alternatives"]]
        counts=responses.groupby("Alternatif").size().reindex(names,fill_value=0).rename("Jumlah Responden").rename_axis("Alternatif").reset_index()
        with ncol2: st.dataframe(counts,use_container_width=True,hide_index=True)
        st.dataframe(responses,use_container_width=True,height=320,hide_index=True)
        d1,d2,d3=st.columns([1,1,3])
        d1.download_button("Unduh data CSV",responses.to_csv(index=False).encode("utf-8-sig"),"data_responden.csv","text/csv")
        with d2:
            confirm=st.checkbox("Konfirmasi hapus")
            if st.button("Hapus seluruh data",disabled=not confirm): clear_responses(); st.success("Data responden dihapus."); st.rerun()

# -------------------------------- KONFIGURASI SPK --------------------------------
elif page == "Konfigurasi SPK":
    page_header("Konfigurasi SPK", "Kelola master alternatif, kriteria, serta metode pembobotan ROC atau Manual yang digunakan dalam perhitungan.")
    tab_c,tab_a,tab_roc,tab_manual=st.tabs(["Kriteria","Alternatif","Bobot ROC","Bobot Manual"])
    with tab_c:
        section("Kelola kriteria", "Ubah nama, aspek, deskripsi, atau atribut; hapus kriteria; dan tambahkan kriteria baru. Kode kriteria dibuat otomatis dan tidak dapat diubah agar relasi data responden tetap aman.")
        crit_view=pd.DataFrame([{ "Kode":x["code"],"Nama Kriteria":x["name"],"Aspek":x["aspect"],"Deskripsi":x.get("description",""),"Atribut":x.get("attribute","BENEFIT")} for x in cfg["criteria"]])
        edit_crit=st.data_editor(crit_view,use_container_width=True,hide_index=True,key=f"criteria_master_editor_{CFG_REV}",disabled=["Kode"],column_config={"Aspek":st.column_config.SelectboxColumn(options=["Keamanan","Kenyamanan"],required=True),"Atribut":st.column_config.SelectboxColumn(options=["BENEFIT","COST"],required=True),"Nama Kriteria":st.column_config.TextColumn(required=True),"Deskripsi":st.column_config.TextColumn(width="large")})
        if st.button("Simpan perubahan kriteria",type="primary"):
            revised=[{"code":r["Kode"],"name":str(r["Nama Kriteria"]).strip(),"aspect":r["Aspek"],"description":str(r["Deskripsi"]),"attribute":r["Atribut"]} for _,r in edit_crit.iterrows()]
            new_cfg={**cfg,"criteria":revised}
            codes=[x["code"] for x in revised]
            new_cfg["roc_order"]=[c for c in cfg.get("roc_order",[]) if c in codes]+[c for c in codes if c not in cfg.get("roc_order",[])]
            new_cfg["manual_weights"]={c:cfg.get("manual_weights",{}).get(c,1.0) for c in codes}
            ok,msg=validate_master(new_cfg)
            if ok: save_config(new_cfg); st.success("Master kriteria diperbarui."); st.rerun()
            else: st.error(msg)
        st.markdown("**Tambah kriteria**")
        with st.form("add_criterion_form"):
            name=st.text_input("Nama kriteria baru")
            aspect=st.selectbox("Aspek",["Keamanan","Kenyamanan"])
            attr=st.selectbox("Atribut TOPSIS",["BENEFIT","COST"],index=0)
            desc=st.text_area("Deskripsi / definisi operasional")
            add=st.form_submit_button("+ Tambahkan kriteria")
        if add:
            nums=[int(m.group(1)) for x in cfg["criteria"] if (m:=re.fullmatch(r"C(\d+)",x["code"]))]
            code=f"C{max(nums,default=0)+1}"
            new_cfg={**cfg,"criteria":cfg["criteria"]+[ {"code":code,"name":name.strip(),"aspect":aspect,"description":desc.strip(),"attribute":attr} ],"roc_order":cfg.get("roc_order",[])+[code],"manual_weights":{**cfg.get("manual_weights",{}),code:1.0}}
            ok,msg=validate_master(new_cfg)
            if ok: save_config(new_cfg); st.success(f"Kriteria {code} ditambahkan."); st.rerun()
            else: st.error(msg)
        st.markdown("**Hapus kriteria**")
        if len(cfg["criteria"])>1:
            with st.form("delete_criterion_form"):
                del_code=st.selectbox("Pilih kriteria",[x["code"] for x in cfg["criteria"]],format_func=lambda c:f"{c} · {next(x['name'] for x in cfg['criteria'] if x['code']==c)}")
                confirm=st.checkbox("Saya memahami kriteria ini akan dikeluarkan dari perhitungan aktif.")
                delete=st.form_submit_button("Hapus kriteria")
            if delete and confirm:
                new_criteria=[x for x in cfg["criteria"] if x["code"]!=del_code]
                new_cfg={**cfg,"criteria":new_criteria,"roc_order":[c for c in cfg.get("roc_order",[]) if c!=del_code],"manual_weights":{k:v for k,v in cfg.get("manual_weights",{}).items() if k!=del_code}}
                save_config(new_cfg); st.success(f"Kriteria {del_code} dihapus dari master aktif. Data lama untuk kode tersebut tetap tersimpan di database, tetapi tidak dipakai dalam perhitungan."); st.rerun()
        else:
            st.caption("Minimal satu kriteria harus dipertahankan.")
    with tab_a:
        section("Kelola alternatif", "Nama alternatif dapat diperbarui, alternatif dapat ditambahkan atau dihapus. Kode alternatif dibuat otomatis dan tetap stabil.")
        alt_view=pd.DataFrame([{"Kode":x["code"],"Nama Alternatif":x["name"]} for x in cfg["alternatives"]])
        edit_alt=st.data_editor(alt_view,use_container_width=True,hide_index=True,key=f"alternative_master_editor_{CFG_REV}",disabled=["Kode"],column_config={"Nama Alternatif":st.column_config.TextColumn(required=True,width="large")})
        if st.button("Simpan perubahan alternatif",type="primary"):
            new_alts=[{"code":r["Kode"],"name":str(r["Nama Alternatif"]).strip()} for _,r in edit_alt.iterrows()]
            old_by_code={x["code"]:x["name"] for x in cfg["alternatives"]}
            new_by_code={x["code"]:x["name"] for x in new_alts}
            new_cfg={**cfg,"alternatives":new_alts}; ok,msg=validate_master(new_cfg)
            if ok:
                from database.db import rename_alternative_data
                rename_alternative_data({old_by_code[k]:new_by_code[k] for k in old_by_code.keys()&new_by_code.keys() if old_by_code[k]!=new_by_code[k]})
                save_config(new_cfg); st.success("Master alternatif diperbarui."); st.rerun()
            else: st.error(msg)
        st.markdown("**Tambah alternatif**")
        with st.form("add_alternative_form"):
            alt_name=st.text_input("Nama alternatif baru")
            add_alt=st.form_submit_button("+ Tambahkan alternatif")
        if add_alt:
            nums=[int(m.group(1)) for x in cfg["alternatives"] if (m:=re.fullmatch(r"A(\d+)",x["code"]))]
            code=f"A{max(nums,default=0)+1}"
            new_cfg={**cfg,"alternatives":cfg["alternatives"]+[{"code":code,"name":alt_name.strip()}]}
            ok,msg=validate_master(new_cfg)
            if ok: save_config(new_cfg); st.success(f"Alternatif {code} ditambahkan."); st.rerun()
            else: st.error(msg)
        st.markdown("**Hapus alternatif**")
        if len(cfg["alternatives"])>2:
            with st.form("delete_alternative_form"):
                del_alt=st.selectbox("Pilih alternatif",cfg["alternatives"],format_func=lambda x:f"{x['code']} · {x['name']}")
                confirm_alt=st.checkbox("Saya memahami alternatif ini tidak akan masuk analisis berikutnya.")
                delete_alt=st.form_submit_button("Hapus alternatif")
            if delete_alt and confirm_alt:
                save_config({**cfg,"alternatives":[x for x in cfg["alternatives"] if x["code"]!=del_alt["code"]]})
                st.warning("Alternatif dikeluarkan dari master aktif. Data responden lama tetap tersimpan, tetapi tidak disertakan pada matriks keputusan.")
                st.rerun()
        else: st.caption("Minimal dua alternatif harus dipertahankan untuk pemeringkatan TOPSIS.")
    with tab_roc:
        section("Pembobotan Rank Order Centroid (ROC)", "Urutkan seluruh kriteria berdasarkan tingkat kepentingan. Peringkat 1 adalah kriteria yang paling penting.")
        rank_map=default_rank_map(cfg["criteria"],cfg.get("roc_order",[]))
        rank_df=pd.DataFrame([{"Kode":x["code"],"Kriteria":x["name"],"Aspek":x["aspect"],"Peringkat":rank_map[x["code"]]} for x in cfg["criteria"]])
        with st.form("roc_config_form"):
            edited_rank=st.data_editor(rank_df,use_container_width=True,hide_index=True,disabled=["Kode","Kriteria","Aspek"],column_config={"Peringkat":st.column_config.NumberColumn(min_value=1,max_value=len(cfg["criteria"]),step=1,format="%d")},key=f"roc_rank_master_editor_{CFG_REV}")
            use_roc=st.form_submit_button("Simpan urutan dan gunakan bobot ROC",type="primary")
            #ada bagian ini yang diubah (bisa dihapus jika bermasalah "st.markdown")
            st.markdown("<style>div[data-testid='stFormSubmitButton'] button, div[data-testid='stFormSubmitButton'] button p { color: #ffffff !important; opacity: 1 !important; }</style>", unsafe_allow_html=True)
        try:
            temp_map={str(r["Kode"]):int(r["Peringkat"]) for _,r in edited_rank.iterrows()}
            preview=calculate_roc_weights(temp_map,cfg["criteria"])
            st.dataframe(preview.style.format({"Bobot":"{:.6f}"}),use_container_width=True,hide_index=True)
            if use_roc:
                new_cfg={**cfg,"roc_order":preview.sort_values("Peringkat")["Kode"].tolist(),"weight_method":"ROC"}
                save_config(new_cfg); st.success("Bobot ROC disimpan dan diaktifkan."); st.rerun()
        except Exception as e: st.error(f"Urutan ROC belum valid: {e}")
        st.markdown("**Rumus Pembobotan ROC yang Digunakan**:")
        st.latex(r"w_j=\frac{1}{n}\sum_{k=j}^{n}\frac{1}{k}")
        st.markdown("**Keterangan simbol:**")
        st.markdown("""
        - $w_j$: bobot kriteria pada peringkat ke-$j$.
        - $n$: jumlah seluruh kriteria yang dinilai.
        - $j$: urutan peringkat kepentingan kriteria ($j = 1, 2, \dots, n$, di mana $j = 1$ adalah kriteria paling prioritas).
        - $k$: indeks penjumlahan urutan peringkat dari $j$ hingga $n$.
        """)
        st.caption("Urutan awal mengikuti lembar BOBOT ROC pada workbook. Pastikan urutan tersebut telah diverifikasi oleh pakar sebelum dipakai sebagai bobot penelitian.")
    with tab_manual:
        section("Pembobotan Manual", "Masukkan nilai kepentingan relatif setiap kriteria. Aplikasi menormalisasi nilai agar total bobot akhir sama dengan 1.")
        manual_df=pd.DataFrame([{"Kode":x["code"],"Kriteria":x["name"],"Aspek":x["aspect"],"Bobot Input":cfg.get("manual_weights",{}).get(x["code"],1.0)} for x in cfg["criteria"]])
        with st.form("manual_config_form"):
            edited_manual=st.data_editor(manual_df,use_container_width=True,hide_index=True,disabled=["Kode","Kriteria","Aspek"],column_config={"Bobot Input":st.column_config.NumberColumn(min_value=0.0,step=0.01,format="%.4f")},key=f"manual_weight_master_editor_{CFG_REV}")
            use_manual=st.form_submit_button("Simpan bobot dan gunakan metode Manual",type="primary")
        try:
            raw_weights={str(r["Kode"]):float(r["Bobot Input"]) for _,r in edited_manual.iterrows()}
            manual_preview=normalize_manual_weights(raw_weights,cfg["criteria"])
            st.dataframe(manual_preview.style.format({"Bobot_Input":"{:.4f}","Bobot":"{:.6f}"}),use_container_width=True,hide_index=True)
            if use_manual:
                save_config({**cfg,"manual_weights":raw_weights,"weight_method":"Manual"}); st.success("Bobot manual disimpan dan diaktifkan."); st.rerun()
        except Exception as e: st.error(f"Bobot manual belum valid: {e}")
    active_method,active_w,active_table=current_weights(cfg)
    st.divider(); st.markdown(f"**Metode yang sedang aktif: {active_method}** · Total bobot: `{active_w.sum():.6f}`")

# -------------------------------- TOPSIS --------------------------------
elif page == "Perhitungan TOPSIS":
    page_header("Perhitungan ROC-TOPSIS", "Lihat agregasi mean, matriks keputusan, tahapan TOPSIS, dan hasil penilaian prioritas penanganan.")
    responses=get_responses(cfg)
    if responses.empty:
        st.info("Belum ada data responden. Masukkan data pada menu Data Responden terlebih dahulu.")
    else:
        try:
            matrix,counts,method,weights,weight_table,analysis=build_context(responses,cfg)
            k1,k2,k3=st.columns(3)
            k1.metric("Metode Pembobotan",method)
            k2.metric("Alternatif",len(cfg["alternatives"]))
            k3.metric("Kriteria",len(cfg["criteria"]))
            section("Hasil akhir perangkingan")
            st.dataframe(analysis["results"].style.format({"D+":"{:.6f}","D-":"{:.6f}","Nilai Preferensi":"{:.6f}"}),use_container_width=True,hide_index=True)
            fig=px.bar(analysis["results"].sort_values("Nilai Preferensi"),x="Nilai Preferensi",y="Alternatif",orientation="h",text="Nilai Preferensi",color="Nilai Preferensi",color_continuous_scale=["#d7eeeb","#087f78"])
            fig.update_traces(texttemplate="%{text:.4f}",textposition="outside")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(l=10,r=50,t=20,b=10),coloraxis_showscale=False)
            st.plotly_chart(fig,use_container_width=True)
            tabs=st.tabs(["Agregasi Mean","Matriks Keputusan","Normalisasi","Normalisasi Terbobot","Solusi Ideal","Jarak & Preferensi"])
            with tabs[0]:
                section("Rumus Agregasi Arithmetic Mean")
                st.latex(r"X_{ij}=\frac{\sum_{r=1}^{m_{ij}}x_{ijr}}{m_{ij}}")
                st.markdown("**Keterangan simbol:**")
                st.markdown("""
                - $X_{ij}$: nilai rata-rata alternatif ke-$i$ pada kriteria ke-$j$.
                - $x_{ijr}$: skor responden ke-$r$ pada alternatif ke-$i$ dan kriteria ke-$j$.
                - $m_{ij}$: jumlah jawaban valid untuk alternatif ke-$i$ pada kriteria ke-$j$.
                - Jawaban kosong/TD tidak dihitung sebagai skor dan tidak masuk penyebut.
                """)
                st.caption("Agregasi dilakukan per alternatif dan per kriteria. Mean skala 1–5 digunakan sebagai pendekatan numerik terhadap data ordinal.")
                section("Jumlah jawaban valid per alternatif dan kriteria")
                st.dataframe(index_column(counts,"Alternatif"),use_container_width=True,hide_index=True)
                section("Hasil agregasi mean")
                mean_long=index_column(matrix,"Alternatif").melt(id_vars="Alternatif",var_name="Kode Kriteria",value_name="Mean")
                st.dataframe(mean_long.style.format({"Mean":"{:.5f}"}),use_container_width=True,hide_index=True,height=280)
            with tabs[1]:
                section("Matriks Keputusan Hasil Agregasi Mean")
                st.latex(r"X = \begin{bmatrix} X_{11} & X_{12} & \cdots & X_{1n} \\ X_{21} & X_{22} & \cdots & X_{2n} \\ \vdots & \vdots & \ddots & \vdots \\ X_{m1} & X_{m2} & \cdots & X_{mn} \end{bmatrix}")
                st.markdown("**Keterangan simbol:**")
                st.markdown("""
                - $X$: matriks keputusan hasil agregasi.
                - $X_{ij}$: nilai rata-rata kinerja alternatif ke-$i$ pada kriteria ke-$j$.
                - $m$: jumlah seluruh alternatif yang dievaluasi ($i = 1, 2, \dots, m$).
                - $n$: jumlah seluruh kriteria penilaian ($j = 1, 2, \dots, n$).
                """)
                st.caption("Baris menunjukkan alternatif kawasan; kolom C1–C18 menunjukkan nilai mean jawaban valid. Nilai lebih besar merepresentasikan tingkat permasalahan yang lebih tinggi.")
                section("Tabel Matriks Keputusan")
                matrix_tabs=st.tabs(["Semua kriteria","Aspek Keamanan","Aspek Kenyamanan"])
                view_sets=[([x["code"] for x in cfg["criteria"]],matrix_tabs[0]),([x["code"] for x in cfg["criteria"] if x["aspect"]=="Keamanan"],matrix_tabs[1]),([x["code"] for x in cfg["criteria"] if x["aspect"]=="Kenyamanan"],matrix_tabs[2])]
                for codes,tab in view_sets:
                    with tab:
                        st.dataframe(index_column(matrix[codes],"Alternatif").style.format({c:"{:.5f}" for c in codes}),use_container_width=True,hide_index=True,height=260)
                st.download_button("Unduh matriks keputusan CSV",index_column(matrix,"Alternatif").to_csv(index=False).encode("utf-8-sig"),"matriks_keputusan.csv","text/csv")
            with tabs[2]: 
                section("Matriks Keputusan Ternormalisasi")
                st.latex(r"R_{ij} = \frac{X_{ij}}{\sqrt{\sum_{i=1}^{m} X_{ij}^2}}")
                st.markdown("**Keterangan simbol:**")
                st.markdown("""
                - $R_{ij}$: nilai elemen matriks keputusan ternormalisasi pada alternatif ke-$i$ dan kriteria ke-$j$.
                - $X_{ij}$: nilai rata-rata kinerja alternatif ke-$i$ pada kriteria ke-$j$ dari matriks keputusan.
                - $m$: jumlah seluruh alternatif yang dievaluasi ($i = 1, 2, \dots, m$).
                """)
                st.caption("Matriks keputusan ternormalisasi (R) menghasilkan nilai dalam rentang 0 hingga 1 untuk menyetarakan skala antar kriteria.")
                section("Hasil Matriks Keputusan yang Ternormalisasi")
                st.dataframe(index_column(analysis["normalized_matrix"],"Alternatif").style.format({c:"{:.6f}" for c in matrix.columns}),use_container_width=True,hide_index=True)
            with tabs[3]: 
                section("Matriks Keputusan Ternormalisasi Terbobot")
                st.latex(r"Y_{ij} = w_j \cdot R_{ij}")
                st.markdown("**Keterangan simbol:**")
                st.markdown("""
                - $Y_{ij}$: nilai elemen matriks ternormalisasi terbobot pada alternatif ke-$i$ dan kriteria ke-$j$.
                - $w_j$: bobot preferensi atau tingkat kepentingan kriteria ke-$j$ (hasil pembobotan ROC).
                - $R_{ij}$: nilai elemen matriks keputusan ternormalisasi pada alternatif ke-$i$ dan kriteria ke-$j$.
                """)
                st.caption("Matriks ternormalisasi terbobot (Y) diperoleh dengan mengalikan setiap nilai ternormalisasi dengan bobot kriteria terkait.")
                section("Hasil Perhitungan Matriks Keputusan Ternormalisasi Terbobot")
                st.dataframe(index_column(analysis["weighted_normalized_matrix"],"Alternatif").style.format({c:"{:.6f}" for c in matrix.columns}),use_container_width=True,hide_index=True)
            with tabs[4]:
                section("Solusi Ideal Positif dan Solusi Ideal Negatif")
                st.latex(r"A^+ = \{y_1^+, y_2^+, \dots, y_n^+\}, \quad A^- = \{y_1^-, y_2^-, \dots, y_n^-\}")
                st.latex(r"""
                y_j^+ = \begin{cases} \max_i Y_{ij}, & \text{jika } j \in \text{Benefit} \\ \min_i Y_{ij}, & \text{jika } j \in \text{Cost} \end{cases}
                \qquad
                y_j^- = \begin{cases} \min_i Y_{ij}, & \text{jika } j \in \text{Benefit} \\ \max_i Y_{ij}, & \text{jika } j \in \text{Cost} \end{cases}
                """)
                st.markdown("**Keterangan simbol:**")
                st.markdown("""
                - $A^+$: himpunan solusi ideal positif (kondisi terbaik yang diharapkan).
                - $A^-$: himpunan solusi ideal negatif (kondisi terburuk yang dihindari).
                - $y_j^+$: nilai ideal positif pada kriteria ke-$j$ berdasarkan matriks ternormalisasi terbobot ($Y_{ij}$).
                - $y_j^-$: nilai ideal negatif pada kriteria ke-$j$ berdasarkan matriks ternormalisasi terbobot ($Y_{ij}$).
                - **Benefit** (keuntungan): kriteria yang semakin besar nilainya semakin diprioritaskan/diharapkan.
                - **Cost** (biaya): kriteria yang semakin kecil nilainya semakin diprioritaskan/diharapkan.
                """)
                st.caption("Solusi ideal positif (A⁺) dan solusi ideal negatif (A⁻) ditentukan dari nilai maksimum dan minimum setiap kriteria berdasarkan jenis atribut kriteria (C), apakah Benefit atau Cost.")
                section("Hasil Perhitungan Solusi ideal positif dan solusi ideal negatif")
                st.dataframe(index_column(analysis["ideal_solutions"],"Kriteria"),use_container_width=True,hide_index=True)
                st.caption("A+ dan A− ditentukan mengikuti atribut setiap kriteria. Jika semua atribut BENEFIT, A+ adalah nilai maksimum dan A− nilai minimum karena model memeringkat kebutuhan penanganan.")
            with tabs[5]: 
                section("Jarak Solusi Ideal dan Nilai Preferensi")
                st.latex(r"D_i^+ = \sqrt{\sum_{j=1}^{n} (y_j^+ - Y_{ij})^2}, \qquad D_i^- = \sqrt{\sum_{j=1}^{n} (Y_{ij} - y_j^-)^2}")
                st.latex(r"V_i = \frac{D_i^-}{D_i^- + D_i^+}")
                st.markdown("**Keterangan simbol:**")
                st.markdown("""
                - $D_i^+$: jarak Euclidean alternatif ke-$i$ terhadap solusi ideal positif ($A^+$).
                - $D_i^-$: jarak Euclidean alternatif ke-$i$ terhadap solusi ideal negatif ($A^-$).
                - $V_i$: nilai preferensi kedekatan relatif alternatif ke-$i$ terhadap solusi ideal (rentang $0$ hingga $1$).
                - $Y_{ij}$: nilai elemen matriks ternormalisasi terbobot pada alternatif ke-$i$ dan kriteria ke-$j$.
                - $y_j^+, y_j^-$: nilai solusi ideal positif dan negatif pada kriteria ke-$j$.
                """)
                st.caption("Semakin besar nilai preferensi (Vᵢ), semakin dekat alternatif tersebut dengan solusi ideal positif dan semakin tinggi prioritas peringkatnya.")
                section("Hasil Perhitungan dan Perangkingan Alternatif")
                st.dataframe(analysis["distance_table"].style.format({"D+":"{:.6f}","D-":"{:.6f}","Nilai Preferensi":"{:.6f}"}),use_container_width=True,hide_index=True)
            if st.button("Simpan perhitungan ini ke Log Audit",type="primary"):
                snapshot=make_snapshot_from_context(responses,matrix,counts,method,weight_table,analysis,cfg)
                audit_id=save_audit_log(method,snapshot)
                st.success(f"Snapshot perhitungan tersimpan sebagai Log #{audit_id}. Lima riwayat terbaru akan dipertahankan.")
                st.rerun()
        except ValueError as e: st.error(f"Perhitungan belum dapat dilakukan: {e}")

# -------------------------------- ANALISIS KAWASAN --------------------------------
elif page == "Analisis Kawasan":
    page_header("Analisis Kondisi Kawasan", "Lihat profil penilaian setiap lokasi berdasarkan aspek Keamanan dan Kenyamanan serta rincian per kriteria.")
    responses=get_responses(cfg)
    if responses.empty: st.info("Belum ada data responden.")
    else:
        try:
            matrix=aggregate_mean(responses,cfg["criteria"],cfg["alternatives"])
            selected=st.selectbox("Pilih kawasan",cfg["alternatives"],format_func=lambda x:f"{x['code']} · {x['name']}")
            row=matrix.loc[selected["name"]]
            sec=[x["code"] for x in cfg["criteria"] if x["aspect"]=="Keamanan"]
            com=[x["code"] for x in cfg["criteria"] if x["aspect"]=="Kenyamanan"]
            m1,m2=st.columns(2)
            if sec: m1.metric("Mean Aspek Keamanan",f"{row[sec].mean():.3f} / 5")
            if com: m2.metric("Mean Aspek Kenyamanan",f"{row[com].mean():.3f} / 5")
            st.caption("Ringkasan aspek merupakan rata-rata sederhana nilai mean kriteria dalam aspek, bukan bobot aspek dan bukan nilai preferensi TOPSIS.")
            detail=pd.DataFrame(cfg["criteria"])
            detail["Nilai Mean"]=detail["code"].map(row.to_dict())
            fig=px.bar(detail,x="Nilai Mean",y="name",color="aspect",orientation="h",range_x=[0,5],color_discrete_sequence=["#087f78","#d5a84d"])
            fig.update_layout(yaxis={"categoryorder":"total ascending"},paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(l=8,r=20,t=15,b=10),legend_title_text="Aspek")
            st.plotly_chart(fig,use_container_width=True)
            st.dataframe(detail[["code","aspect","name","attribute","Nilai Mean"]].rename(columns={"code":"Kode","aspect":"Aspek","name":"Kriteria","attribute":"Atribut"}).style.format({"Nilai Mean":"{:.4f}"}),use_container_width=True,hide_index=True)
            section("Perbandingan mean aspek seluruh kawasan")
            rows=[]
            for alt in cfg["alternatives"]:
                vals=matrix.loc[alt["name"]]
                if sec: rows.append({"Alternatif":alt["name"],"Aspek":"Keamanan","Mean":float(vals[sec].mean())})
                if com: rows.append({"Alternatif":alt["name"],"Aspek":"Kenyamanan","Mean":float(vals[com].mean())})
            af=pd.DataFrame(rows)
            chart=px.bar(af,x="Alternatif",y="Mean",color="Aspek",barmode="group",range_y=[0,5],color_discrete_sequence=["#087f78","#d5a84d"])
            chart.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(chart,use_container_width=True)
        except ValueError as e: st.error(str(e))

# -------------------------------- SENSITIVITY ANALYSIS--------------------------------
elif page == "Analisis Sensitivitas":
    page_header("Analisis Sensitivitas", "Uji perubahan bobot masing-masing kriteria untuk melihat kestabilan nilai preferensi dan urutan prioritas TOPSIS.")
    responses=get_responses(cfg)
    if responses.empty: st.info("Belum ada data responden.")
    else:
        delta=st.slider("Perubahan relatif bobot yang diuji",5,30,10,5,format="%d%%")
        if st.button("Jalankan analisis sensitivitas",type="primary"):
            try:
                matrix=aggregate_mean(responses,cfg["criteria"],cfg["alternatives"])
                method,weights,wt=current_weights(cfg)
                summary,detail=run_sensitivity(matrix,weights,cfg["criteria"],cfg["alternatives"],delta/100)
                st.session_state["sens_summary"]=summary; st.session_state["sens_detail"]=detail
                st.success(f"Selesai: {len(detail)} skenario diuji (setiap kriteria naik dan turun).")
            except ValueError as e: st.error(str(e))
        if "sens_detail" in st.session_state:
            summary=st.session_state["sens_summary"]; detail=st.session_state["sens_detail"]
            a,b,c=st.columns(3)
            a.metric("Jumlah skenario",len(detail)); b.metric("Pemenang tetap",f"{summary.iloc[0]['Persentase Pemenang Tetap']:.1f}%"); c.metric("Rata-rata Spearman",f"{summary.iloc[0]['Rata-rata Korelasi Spearman']:.4f}")
            st.dataframe(summary,use_container_width=True,hide_index=True)
            st.dataframe(detail,use_container_width=True,hide_index=True,height=430)
            st.download_button("Unduh analisis sensitivitas CSV",detail.to_csv(index=False).encode("utf-8-sig"),"analisis_sensitivitas.csv","text/csv")
        else: st.caption("Setiap skenario mengubah satu bobot secara relatif, lalu menormalisasi ulang seluruh bobot agar total tetap 1.")

# -------------------------------- REPORTS & AUDIT --------------------------------
elif page == "Laporan & Ekspor":
    page_header("Laporan, Ekspor & Log Audit", "Ekspor laporan lengkap ROC-TOPSIS dan kelola maksimal lima riwayat perhitungan terakhir.")
    responses=get_responses(cfg)
    current_snapshot=None
    if responses.empty:
        st.info("Belum ada data responden. Laporan baru dapat dibuat setelah data tersedia.")
    else:
        try:
            matrix,counts,method,weights,wt,analysis=build_context(responses,cfg)
            current_snapshot=make_snapshot_from_context(responses,matrix,counts,method,wt,analysis,cfg)
            section("Laporan perhitungan terkini")
            st.markdown(f"Metode pembobotan aktif: **{method}** · {len(responses)} responden · {len(cfg['alternatives'])} alternatif · {len(cfg['criteria'])} kriteria.")
            x,y=st.columns([1,1])
            with x:
                st.download_button("⬇️ Download laporan ROC-TOPSIS (Excel)",make_report(current_snapshot),"laporan_roc_topsis_terkini.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",type="primary",use_container_width=True)
            with y:
                if st.button("Simpan perhitungan ini ke Log Audit",use_container_width=True):
                    audit_id=save_audit_log(method,current_snapshot)
                    st.success(f"Perhitungan tersimpan sebagai log #{audit_id}. Maksimal lima riwayat terbaru disimpan."); st.rerun()
            st.caption("Laporan mencakup data responden, jumlah jawaban valid, agregasi mean, bobot, matriks keputusan, normalisasi, normalisasi terbobot, solusi ideal, jarak, nilai preferensi, dan peringkat.")
        except ValueError as e: st.warning(f"Laporan belum dapat dibuat: {e}")
    st.divider()
    section("Log audit · maksimal 5 perhitungan terakhir", "Setiap log menyimpan snapshot konfigurasi, data responden, bobot, matriks perhitungan, dan hasil peringkat pada saat disimpan.")
    logs=load_audit_logs()
    if not logs:
        st.info("Belum ada log audit. Simpan perhitungan terkini untuk membuat riwayat pertama.")
    else:
        st.caption(f"Tersimpan {len(logs)} dari maksimal 5 riwayat.")
        for log in logs:
            label=f"Log #{log['audit_id']} · {log['created_at']} · Pembobotan {log['method']}"
            with st.expander(label,expanded=False):
                try:
                    snap=json.loads(log["snapshot_json"])
                    results=pd.read_json(StringIO(snap["results"]),orient="split")
                    st.dataframe(results,use_container_width=True,hide_index=True)
                    dl,delc=st.columns([1,1])
                    with dl:
                        st.download_button("Download laporan log ini",make_report(snap),f"laporan_roc_topsis_log_{log['audit_id']}.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key=f"download_audit_{log['audit_id']}",use_container_width=True)
                    with delc:
                        if st.button("Hapus riwayat ini",key=f"delete_audit_{log['audit_id']}",use_container_width=True):
                            delete_audit_log(log["audit_id"]); st.success("Log audit dihapus."); st.rerun()
                except Exception as e: st.error(f"Snapshot log tidak dapat dibaca: {e}")
        confirm=st.checkbox("Saya yakin ingin menghapus seluruh log audit",key="confirm_clear_audit")
        if st.button("Hapus semua log audit",disabled=not confirm): clear_audit_logs(); st.success("Seluruh log audit dihapus."); st.rerun()

# -------------------------------- GUIDE --------------------------------
elif page == "Panduan Penggunaan":
    page_header("Panduan Penggunaan", "Panduan singkat untuk menjalankan alur pengolahan data dan membaca keluaran sistem.")
    steps=[
        ("01 · Rencanakan sampel (Jika Total Populasi Tidak Diketahui)","Pada Data Responden, hitung jumlah sampel menggunakan Rumus Lemeshow dan lihat jumlah sampel data yang harus digunakan."),
        ("02 · Masukkan data pengunjung","Masukkan skor satu per satu/tabel secara manual atau unggah file CSV/XLSX dengan kolom ID_Responden, Alternatif, dan kode kriteria aktif."),
        ("03 · Atur konfigurasi SPK","Pada Konfigurasi SPK, kelola alternatif, kriteria, jenis atribut, urutan ROC, atau bobot manual."),
        ("04 · Periksa agregasi dan matriks keputusan","Pada Perhitungan TOPSIS, tab Agregasi Mean menampilkan rumus dan jumlah jawaban valid. Tab Matriks Keputusan menampilkan mean per alternatif-kriteria."),
        ("05 · Tinjau hasil TOPSIS","Periksa matriks normalisasi, normalisasi terbobot, solusi ideal, jarak, nilai preferensi, dan peringkat."),
        ("06 · Simpan laporan dan audit","Pada Laporan & Ekspor, unduh workbook Excel atau simpan snapshot ke log audit. Sistem menyimpan lima riwayat terbaru."),
    ]
    for title,body in steps:
        st.markdown(f'<div class="info-card" style="margin:.55rem 0"><div class="eyebrow">{title}</div><div style="color:#526774;margin-top:6px">{body}</div></div>',unsafe_allow_html=True)
    st.warning("Nilai preferensi TOPSIS merupakan peringkat relatif antara alternatif yang dimasukkan. Peringkat teratas berarti prioritas penanganan relatif tertinggi berdasarkan data, kriteria, dan bobot aktif; bukan penetapan resmi tingkat kriminalitas atau status aman/tidak aman kawasan.")
    section("Catatan metodologis")
    st.markdown("- Penilaian responden merepresentasikan pengalaman dan persepsi pengunjung, bukan statistik kriminal resmi.\n- Pembagian sampel sama rata merupakan alokasi kuota, bukan bukti otomatis bahwa sampel mewakili populasi.\n- Penggunaan jumlah sampel untuk setiap data alternatif yang digunakan tidak harus sama rata.")

