"""Ukuran sampel Lemeshow untuk populasi yang tidak diketahui."""
import math
Z_VALUES={90:1.6448536269514722,95:1.959963984540054,99:2.5758293035489004}

def lemeshow_sample_size(confidence=95,p=0.5,margin_error=0.1,n_alternatives=3):
    if confidence not in Z_VALUES: raise ValueError("Tingkat kepercayaan harus 90, 95, atau 99%.")
    if not 0<p<1: raise ValueError("P harus di antara 0 dan 1.")
    if not 0<margin_error<1: raise ValueError("Margin of error harus di antara 0 dan 1.")
    if n_alternatives<1: raise ValueError("Jumlah alternatif minimal 1.")
    z=Z_VALUES[confidence]; raw=z*z*p*(1-p)/(margin_error**2); n=math.ceil(raw); quota=math.ceil(n/n_alternatives)
    return {"confidence":confidence,"z":z,"p":p,"margin_error":margin_error,"n_raw":raw,"n_min":n,"per_site":quota,"allocated":quota*n_alternatives}
