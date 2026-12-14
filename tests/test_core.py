import pandas as pd
import numpy as np
from core.aggregation import aggregate_mean, valid_response_counts
from core.weighting import calculate_roc_weights, normalize_manual_weights, weights_series
from core.topsis import calculate_topsis
from core.validation import validate_dataset
from core.sensitivity import run_sensitivity

CR=[{"code":"C1","name":"Gangguan","aspect":"Keamanan","description":"","attribute":"BENEFIT"},{"code":"C2","name":"Kebersihan","aspect":"Kenyamanan","description":"","attribute":"BENEFIT"}]
AL=[{"code":"A1","name":"Kawasan 1"},{"code":"A2","name":"Kawasan 2"},{"code":"A3","name":"Kawasan 3"}]


def sample():
    return pd.DataFrame([
        {"ID_Responden":"R1","Alternatif":"Kawasan 1","C1":1,"C2":2},
        {"ID_Responden":"R2","Alternatif":"Kawasan 1","C1":3,"C2":None},
        {"ID_Responden":"R3","Alternatif":"Kawasan 2","C1":4,"C2":4},
        {"ID_Responden":"R4","Alternatif":"Kawasan 3","C1":5,"C2":5},
    ])


def test_aggregation_mean_and_missing_handling():
    m=aggregate_mean(sample(),CR,AL)
    assert np.isclose(m.loc["Kawasan 1","C1"],2.0)
    assert np.isclose(m.loc["Kawasan 1","C2"],2.0)
    c=valid_response_counts(sample(),CR,AL)
    assert c.loc["Kawasan 1","C2"]==1


def test_roc_weights_sum_to_one():
    wt=calculate_roc_weights({"C1":1,"C2":2},CR)
    assert np.isclose(wt.Bobot.sum(),1)
    assert wt.iloc[0].Kode=="C1"


def test_manual_weights_normalized():
    wt=normalize_manual_weights({"C1":2,"C2":1},CR)
    assert np.isclose(wt.Bobot.sum(),1)
    assert np.isclose(wt.loc[wt.Kode=="C1","Bobot"].iloc[0],2/3)


def test_topsis_benefit_higher_problem_means_higher_priority():
    matrix=pd.DataFrame([[1,1],[3,3],[5,5]],index=[x["name"] for x in AL],columns=["C1","C2"])
    w=pd.Series({"C1":.5,"C2":.5})
    result=calculate_topsis(matrix,w,CR,AL)["results"]
    assert result.iloc[0]["Kode Alternatif"]=="A3"
    assert np.isclose(result.iloc[0]["Nilai Preferensi"],1)


def test_dynamic_validation():
    raw=sample()
    clean,errors,warnings=validate_dataset(raw,CR,AL)
    assert not errors
    assert len(clean)==4
    bad=raw.copy(); bad.loc[0,"C1"]=6
    _,errors,_=validate_dataset(bad,CR,AL)
    assert errors


def test_sensitivity_all_criteria():
    matrix=pd.DataFrame([[1,2],[3,3],[5,4]],index=[x["name"] for x in AL],columns=["C1","C2"])
    weights=pd.Series({"C1":.5,"C2":.5})
    summary,detail=run_sensitivity(matrix,weights,CR,AL,.1)
    assert len(detail)==4
    assert summary.iloc[0]["Jumlah Skenario"]==4


def test_report_excel_is_generated():
    from core.reporting import make_report
    from database.db import make_snapshot
    from core.aggregation import valid_response_counts
    responses=sample()
    matrix=aggregate_mean(responses,CR,AL)
    counts=valid_response_counts(responses,CR,AL)
    weight_table=calculate_roc_weights({"C1":1,"C2":2},CR)
    weights=weights_series(weight_table,CR)
    analysis=calculate_topsis(matrix,weights,CR,AL)
    snap=make_snapshot(responses,matrix,counts,"ROC",weight_table,analysis,CR,AL)
    report=make_report(snap)
    assert report[:2]==b"PK"
    assert len(report)>3000
