"""Pembuatan workbook laporan ROC-TOPSIS."""
from __future__ import annotations
from io import BytesIO, StringIO
import pandas as pd


def index_column(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    temp=frame.copy()
    temp.index.name=label
    return temp.reset_index()


def make_report(snapshot: dict) -> bytes:
    frames={
        "Data_Responden":pd.read_json(StringIO(snapshot["responses"]),orient="split"),
        "Agregasi_Mean":pd.read_json(StringIO(snapshot["matrix"]),orient="split"),
        "Jumlah_Jawaban_Valid":pd.read_json(StringIO(snapshot["counts"]),orient="split"),
        "Bobot":pd.read_json(StringIO(snapshot["weight_table"]),orient="split"),
        "Matriks_Keputusan":pd.read_json(StringIO(snapshot["decision_matrix"]),orient="split"),
        "Normalisasi":pd.read_json(StringIO(snapshot["normalized_matrix"]),orient="split"),
        "Normalisasi_Terbobot":pd.read_json(StringIO(snapshot["weighted_normalized_matrix"]),orient="split"),
        "Solusi_Ideal":pd.read_json(StringIO(snapshot["ideal_solutions"]),orient="split"),
        "Jarak_Preferensi":pd.read_json(StringIO(snapshot["distance_table"]),orient="split"),
        "Hasil_Peringkat":pd.read_json(StringIO(snapshot["results"]),orient="split"),
    }
    summary=pd.DataFrame([
        {"Informasi":"Metode Pembobotan","Nilai":snapshot.get("method","-")},
        {"Informasi":"Metode Perangkingan","Nilai":"TOPSIS"},
        {"Informasi":"Jumlah Alternatif","Nilai":len(snapshot.get("alternatives",[]))},
        {"Informasi":"Jumlah Kriteria","Nilai":len(snapshot.get("criteria",[]))},
        {"Informasi":"Arah Skor","Nilai":"1 = masalah rendah; 5 = masalah tinggi"},
    ])
    output=BytesIO()
    with pd.ExcelWriter(output,engine="xlsxwriter") as writer:
        summary.to_excel(writer,sheet_name="Ringkasan",index=False)
        for name,frame in frames.items():
            if name in {"Agregasi_Mean","Jumlah_Jawaban_Valid","Matriks_Keputusan","Normalisasi","Normalisasi_Terbobot"}:
                frame=index_column(frame,"Alternatif")
            elif name=="Solusi_Ideal":
                frame=index_column(frame,"Kriteria")
            frame.to_excel(writer,sheet_name=name[:31],index=False)
        workbook=writer.book
        header=workbook.add_format({"bold":True,"font_color":"#FFFFFF","bg_color":"#0B756F","text_wrap":True,"valign":"vcenter"})
        numeric=workbook.add_format({"num_format":"0.000000"})
        for ws in writer.sheets.values():
            ws.freeze_panes(1,1)
            ws.set_row(0,28,header)
            ws.set_column(0,0,34)
            ws.set_column(1,30,18,numeric)
    output.seek(0)
    return output.getvalue()
