"""Run python smoke_site.py next to app.py with the deployment requirements.
Only PubChem is stubbed. The actual molecular models, plots, table and downloads run.
"""
import io
import json
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

import numpy as np
import pandas as pd
import requests
from openpyxl import load_workbook
from streamlit.proto.Common_pb2 import FileURLs
from streamlit.runtime import Runtime
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().with_name("app.py")
SAMPLES = {
    "aniline": ("Aniline", "C1=CC=C(C=C1)N"),
    "4-fluoroaniline": ("4-Fluoroaniline", "C1=CC(=CC=C1N)F"),
    "benzophenone": ("Benzophenone", "C1=CC=C(C=C1)C(=O)C2=CC=CC=C2"),
    "3-fluoroanisole": ("3-Fluoroanisole", "COc1cccc(F)c1"),
    "ethanol": ("Ethanol", "CCO"),
}
SAMPLES["phenol"] = ("Phenol", "OC1=CC=CC=C1")
SAMPLES["guaiacol"] = ("Guaiacol", "COc1ccccc1O")
SAMPLES["hydroquinone"] = ("Hydroquinone", "Oc1ccc(O)cc1")
SAMPLES["62-53-3"] = SAMPLES["aniline"]
storage = []


def pubchem(url, timeout):
    assert url.startswith("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/")
    storage[:] = [Runtime.instance().media_file_mgr._storage]
    identifier = unquote(url.split("/name/", 1)[1].split("/property/", 1)[0])
    response = requests.Response()
    if identifier not in SAMPLES:
        response.status_code = 404
        return response
    name, smiles = SAMPLES[identifier]
    row = dict(ConnectivitySMILES=smiles, Title=name)
    response.status_code = 200
    response._content = json.dumps({"PropertyTable": {"Properties": [row]}}).encode()
    return response


def check(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def run(at):
    next(btn for btn in at.button if "Run Prediction" in btn.label).click().run()
    check(at)
    df = at.session_state["pred_df"]
    assert len(at.dataframe[0].value) == len(df)
    assert at.dataframe[0].value["E_ox_source"].tolist() == df.E_ox_source.tolist()
    payload = {}
    for button in at.get("download_button"):
        obj = storage[-1].get_file(button.proto.url.split("/")[-1])
        payload[obj.filename] = obj.content
    csv = pd.read_csv(io.BytesIO(payload["brc_predictions.csv"]), encoding="utf-8-sig")
    book = load_workbook(io.BytesIO(payload["brc_predictions.xlsx"]), data_only=True)
    rows = list(book["Predictions"].values)
    xl = pd.DataFrame(rows[1:], columns=rows[0])
    for output in (xl, csv, at.dataframe[1].value):
        assert output["E′ source / status"].tolist() == df.E_ox_source.tolist()
        assert output["E′ DOI"].fillna("").tolist() == df.E_ox_doi.tolist()
        screens = output["General screen (V, medium unverified)"].astype(float)
        assert np.allclose(screens, df.E_ox_screen, equal_nan=True)
    assert np.allclose(csv["E' (V)"], df.E_ox_SHE, equal_nan=True)
    assert np.allclose(xl["E_ox (V SHE)"].astype(float), df.E_ox_SHE, atol=.000051, equal_nan=True)
    return df


def mark(at, indices):
    at.session_state["_table_editor"] = {
        "edited_rows": {i: {"_mark": True} for i in indices}, "added_rows": [], "deleted_rows": []
    }
    at.run()
    check(at)
    chart = json.loads(at.get("plotly_chart")[0].proto.spec)
    return [v["text"] for v in chart["layout"].get("annotations", []) if v["text"].startswith("E′")]


def smoke():
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    check(at)
    names = ["aniline", "4-fluoroaniline", "benzophenone", "3-fluoroanisole", "62-53-3"]
    at.text_area[0].input("\n".join(names + ["unresolved"]))
    df = run(at)
    assert df.Identifier.tolist() == names
    assert at.session_state["errors"][0]["identifier"] == "unresolved"
    assert df.E_ox_source.tolist() == ["Literature", "Model", "Outside domain", "Extrapolation", "Literature"]
    assert np.allclose(df.E_ox_SHE, [1.02, 1.1053, np.nan, 1.6982, 1.02], atol=.001, equal_nan=True)
    assert df.E_ox_doi.iloc[0] == "10.1021/ja00083a030"
    assert np.allclose(df.E_ox_screen, [np.nan, np.nan, 1.06676, np.nan, np.nan], atol=1e-5, equal_nan=True)
    assert np.allclose(df.ET, [310.400604, 319.283533, 271.363064, 322.810952, 310.400604], atol=1e-5)
    assert np.allclose(df.E0_ground, [-1.934438, -1.405060, -1.671570, -1.469977, -1.934438], atol=1e-5)
    assert np.allclose(df.E0_triplet, df.E0_ground + df.ET / 96.485)
    assert df.Phi_ISC_Label.tolist() == ["medium", "medium", "high", "medium", "medium"]
    assert df.Absorb_Class.tolist() == ["low", "low", "medium", "low", "low"]
    lines = mark(at, [0, 1, 2, 3, 4])
    assert len(lines) == 2 and any("1.020" in v for v in lines) and any("1.105" in v for v in lines)
    at.text_area[0].input("benzophenone\nethanol")
    df = run(at)
    assert df.E_ox_SHE.isna().all() and df.E_ox_screen.notna().all()
    assert not at.session_state["_hl_cnames"]
    assert not mark(at, [0, 1])
    at.text_area[0].input("phenol\nguaiacol\nhydroquinone")
    df = run(at)
    assert df.E_ox_source.tolist() == ["Derived", "Model", "Derived"]
    assert np.allclose(df.E_ox_SHE, [1.5, 1.3215, 1.07], atol=.001)
    assert df.E_ox_version.str.startswith("Aq-2").all()
    assert df.E_ox_doi.iloc[0] == "10.1021/ct4004433"
    upload = AppTest.from_file(str(APP), default_timeout=90).run()
    upload.radio[0].set_value(upload.radio[0].options[1]).run()
    check(upload)
    csv = b"name,cas,abundance\naniline,,0.2\n,62-53-3,0.3\nbenzophenone,,0.5\n"
    rec = UploadedFileRec("smoke", "sample.csv", "text/csv", csv)
    upload.session_state[upload.get("file_uploader")[0].proto.id] = UploadedFile(rec, FileURLs())
    upload.checkbox[0].check()
    df = run(upload)
    assert df.Abundance.tolist() == [.2, .3, .5]
    assert np.allclose(df.E_ox_SHE, [1.02, 1.02, np.nan], equal_nan=True)
    print("PASS • five endpoints, Aq-2 status and provenance, chart, exclusions, CSV upload, CSV and Excel exports")


if __name__ == "__main__":
    with patch("requests.get", side_effect=pubchem):
        smoke()
