"""train.py - Pipeline pelatihan Sales Forecasting UMKM.

Langkah:
  1. Muat transaksi (Kaggle atau CSV lokal), hanya order berstatus 'Selesai'
  2. Agregasi ke total penjualan harian (hari tanpa transaksi = 0)
  3. Gabungkan cuaca Open-Meteo
  4. Uji hipotesis (korelasi Spearman) untuk cuaca, weekend, promo, gajian
  5. Bandingkan baseline dan model dengan validasi berurutan waktu (TimeSeriesSplit)
     + holdout 20% data terakhir yang tidak dipakai untuk memilih model
  6. Pilih model dengan aturan 1-standard-error (utamakan yang paling sederhana)
  7. Latih ulang di seluruh data dan simpan ke model/bundle.joblib

Pakai:
  python train.py                      # data dari kagglehub
  python train.py --csv transaksi.csv  # data transaksi lokal
"""
import argparse
import datetime as dt
import os

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import FITUR_SET, KANAL_ONLINE, buat_fitur, tandai_libur

LAT, LON = -6.27036, 106.88926  # titik cuaca (sama seperti notebook awal)
N_SPLITS = 5
RASIO_HOLDOUT = 0.2


# ----------------------------------------------------------------- data
def muat_transaksi(path_csv=None):
    if path_csv:
        return pd.read_csv(path_csv)
    import kagglehub
    from kagglehub import KaggleDatasetAdapter

    muat = getattr(kagglehub, "dataset_load", None) or kagglehub.load_dataset  # nama baru / lama
    return muat(
        KaggleDatasetAdapter.PANDAS,
        "frskawjy/analisis-data-penjualan-usaha-jabodetabek",
        "dataset_penjualan_promosi_umkm.csv",
    )


def bangun_harian(df):
    d = df.copy()
    d["transaction_date"] = pd.to_datetime(d["transaction_date"])
    print("Status order:\n", d["order_status"].value_counts().to_string())
    d = d[d["order_status"].astype(str).str.lower() == "selesai"].copy()
    d["discount_amount"] = pd.to_numeric(d["discount_amount"], errors="coerce").fillna(0)
    d["is_promo"] = (d["discount_amount"] > 0).astype(int)
    d["is_online"] = d["sales_channel"].astype(str).str.lower().isin(KANAL_ONLINE).astype(int)

    harian = d.groupby("transaction_date").agg(
        total=("quantity", "sum"),
        online=("is_online", "sum"),
        promo=("is_promo", "mean"),
    )
    rentang = pd.date_range(harian.index.min(), harian.index.max(), freq="D")
    harian = harian.reindex(rentang)
    harian[["total", "online"]] = harian[["total", "online"]].fillna(0)  # hari kosong = 0 penjualan
    harian["promo"] = harian["promo"].fillna(0)
    harian.index.name = "tanggal"

    share = d.groupby("product_name")["quantity"].sum()
    share = (share / share.sum()).sort_values(ascending=False)

    # Parameter ekonomi untuk simulasi promo (rata-rata historis, bisa diubah pemilik di aplikasi)
    gross = pd.to_numeric(d["gross_sales"], errors="coerce").fillna(0)
    m = d["discount_amount"] > 0
    ekonomi = dict(
        harga_rata2=float(gross.sum() / d["quantity"].sum()),
        diskon_promo=float(d.loc[m, "discount_amount"].sum() / gross[m].sum()) if m.any() else 0.0,
    )
    return harian, share, ekonomi


def muat_cuaca(path, awal, akhir):
    if os.path.exists(path):
        c = pd.read_csv(path)
    else:
        print("Menarik cuaca dari Open-Meteo archive ...")
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params=dict(
                latitude=LAT, longitude=LON,
                start_date=awal.strftime("%Y-%m-%d"), end_date=akhir.strftime("%Y-%m-%d"),
                daily="temperature_2m_mean,precipitation_sum", timezone="Asia/Jakarta",
            ),
            timeout=30,
        )
        r.raise_for_status()
        j = r.json()["daily"]
        c = pd.DataFrame({"Tanggal": j["time"], "Suhu_Rata": j["temperature_2m_mean"],
                          "Curah_Hujan": j["precipitation_sum"]})
        c.to_csv(path, index=False)
    c["Tanggal"] = pd.to_datetime(c["Tanggal"])
    c = c.rename(columns={"Tanggal": "tanggal", "Suhu_Rata": "suhu", "Curah_Hujan": "hujan"})
    return c.set_index("tanggal")[["suhu", "hujan"]]


# ----------------------------------------------------------------- model
def kandidat():
    """(nama, himpunan fitur, pabrik model), urut dari yang paling sederhana."""
    poisson = lambda: make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-2, max_iter=3000))
    rf = lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1)
    c = [
        ("Baseline: rata-rata", "Hari", lambda: DummyRegressor(strategy="mean")),
        ("Baseline: rata-rata per hari", "Hari", lambda: LinearRegression()),
    ]
    c += [(f"Poisson | {fs}", fs, poisson) for fs in FITUR_SET]
    c += [(f"RandomForest | {fs}", fs, rf) for fs in FITUR_SET]
    return c


def cv_skor(pabrik, X, y):
    maes, residu = [], []
    for tr, te in TimeSeriesSplit(n_splits=N_SPLITS).split(X):
        m = pabrik().fit(X.iloc[tr], y.iloc[tr])
        p = m.predict(X.iloc[te])
        maes.append(mean_absolute_error(y.iloc[te], p))
        residu.append(y.iloc[te].values - p)
    return np.array(maes), np.concatenate(residu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None, help="CSV transaksi lokal (opsional)")
    ap.add_argument("--cuaca", default="cuaca_jakarta_2025_openmeteo.csv")
    ap.add_argument("--out", default="model/bundle.joblib")
    ap.add_argument("--model", default=None,
                    help='Paksa model tertentu, mis. "RandomForest | Hari+Promo+Gajian" (default: aturan 1-SE)')
    a = ap.parse_args()

    # 1-3. Data
    harian, share, ekonomi = bangun_harian(muat_transaksi(a.csv))
    cuaca = muat_cuaca(a.cuaca, harian.index.min(), harian.index.max())
    harian = harian.join(cuaca)
    n_kosong = int(harian[["suhu", "hujan"]].isna().sum().sum())
    if n_kosong:
        print(f"PERINGATAN: {n_kosong} nilai cuaca kosong, diisi interpolasi.")
        harian[["suhu", "hujan"]] = harian[["suhu", "hujan"]].interpolate(limit_direction="both")
    harian["weekend"] = (harian.index.day_of_week >= 5).astype(int)
    harian["gajian"] = ((harian.index.day >= 25) | (harian.index.day <= 2)).astype(int)
    harian["libur"] = tandai_libur(harian.index)
    print(f"\nData harian: {len(harian)} hari, rata-rata {harian['total'].mean():.1f} porsi/hari")

    # 4. Uji hipotesis
    baris = []
    faktor = [("hujan", "Curah hujan"), ("suhu", "Suhu rata-rata"), ("weekend", "Weekend"),
              ("promo", "Rasio promo"), ("gajian", "Tanggal gajian"),
              ("libur", "Hari libur / cuti bersama")]
    alpha = 0.05 / len(faktor)  # koreksi Bonferroni untuk beberapa hipotesis sekaligus
    print(f"Ambang signifikan setelah koreksi Bonferroni: p < {alpha:.4f}")
    for kol, label in faktor:
        r1, p1 = spearmanr(harian[kol], harian["total"])
        r2, p2 = spearmanr(harian[kol], harian["online"])
        baris.append({"Faktor": label, "r (total)": r1, "p (total)": p1,
                      "r (online)": r2, "p (online)": p2,
                      "Signifikan (Bonferroni)": "Ya" if p1 < alpha else "Tidak"})
    korelasi = pd.DataFrame(baris)
    print("\nKorelasi Spearman:\n", korelasi.round(3).to_string(index=False))

    # 5. Validasi berurutan waktu + holdout
    X_all, y = buat_fitur(harian), harian["total"].astype(float)
    n_dev = int(len(harian) * (1 - RASIO_HOLDOUT))
    hasil, residu_cv, pred_hold = [], {}, {}
    for nama, fs, pabrik in kandidat():
        cols = FITUR_SET[fs]
        maes, res = cv_skor(pabrik, X_all.iloc[:n_dev][cols], y.iloc[:n_dev])
        m = pabrik().fit(X_all.iloc[:n_dev][cols], y.iloc[:n_dev])
        p = m.predict(X_all.iloc[n_dev:][cols])
        yt = y.iloc[n_dev:].values
        hasil.append({
            "Model": nama, "Fitur": fs,
            "MAE CV": maes.mean(), "SD CV": maes.std(ddof=1),
            "MAE holdout": mean_absolute_error(yt, p),
            "RMSE holdout": float(np.sqrt(mean_squared_error(yt, p))),
            "WAPE holdout (%)": 100 * np.abs(yt - p).sum() / yt.sum(),
        })
        residu_cv[nama], pred_hold[nama] = res, p
    tabel = pd.DataFrame(hasil)

    # 6. Pilih model: aturan 1-SE (paling sederhana yang setara dengan yang terbaik)
    i_best = tabel["MAE CV"].idxmin()
    batas = tabel.loc[i_best, "MAE CV"] + tabel.loc[i_best, "SD CV"] / np.sqrt(N_SPLITS)
    i_pilih = tabel.index[tabel["MAE CV"] <= batas][0]
    cara_pilih = "aturan 1-SE"
    if a.model:
        if a.model not in set(tabel["Model"]):
            raise SystemExit(f"Model '{a.model}' tidak ada. Pilihan: {list(tabel['Model'])}")
        i_pilih, cara_pilih = tabel.index[tabel["Model"] == a.model][0], "dipilih manual"
    tabel["Dipilih"] = ["Ya" if i == i_pilih else "" for i in tabel.index]
    nama_pilih, fs_pilih = tabel.loc[i_pilih, "Model"], tabel.loc[i_pilih, "Fitur"]
    pabrik_pilih = {n: f for n, _, f in kandidat()}[nama_pilih]
    cols = FITUR_SET[fs_pilih]
    print("\nHasil model:\n", tabel.drop(columns="Fitur").round(3).to_string(index=False))
    print(f"\nTerbaik di CV : {tabel.loc[i_best, 'Model']}")
    print(f"Dipilih ({cara_pilih}): {nama_pilih}")

    # Efek menambah cuaca (perbandingan berpasangan pada CV)
    ablasi = []
    for fam in ["Poisson", "RandomForest"]:
        a0 = tabel.loc[tabel["Model"] == f"{fam} | Hari+Promo", "MAE CV"].iloc[0]
        a1 = tabel.loc[tabel["Model"] == f"{fam} | Hari+Promo+Cuaca", "MAE CV"].iloc[0]
        ablasi.append({"Model": fam, "MAE tanpa cuaca": a0, "MAE dengan cuaca": a1,
                       "Perubahan (%)": 100 * (a1 - a0) / a0})
    ablasi = pd.DataFrame(ablasi)
    abl_libur = []
    for fam in ["Poisson", "RandomForest"]:
        a0 = tabel.loc[tabel["Model"] == f"{fam} | Hari+Promo+Gajian", "MAE CV"].iloc[0]
        a1 = tabel.loc[tabel["Model"] == f"{fam} | Hari+Promo+Gajian+Libur", "MAE CV"].iloc[0]
        abl_libur.append({"Model": fam, "MAE tanpa libur": a0, "MAE dengan libur": a1,
                          "Perubahan (%)": 100 * (a1 - a0) / a0})
    ablasi_libur = pd.DataFrame(abl_libur)
    print("\nEfek menambah hari libur:\n", ablasi_libur.round(3).to_string(index=False))

    hk = harian[harian["weekend"] == 0]
    ringkas_libur = dict(
        n_libur=int(harian["libur"].sum()), n_libur_hk=int(hk["libur"].sum()),
        rata_libur_hk=float(hk.loc[hk["libur"] == 1, "total"].mean()) if hk["libur"].sum() else float("nan"),
        rata_biasa_hk=float(hk.loc[hk["libur"] == 0, "total"].mean()),
    )
    print("Ringkasan libur:", {k: round(v, 2) for k, v in ringkas_libur.items()})
    print("\nEfek menambah cuaca:\n", ablasi.round(3).to_string(index=False))

    # 7. Latih ulang di semua data, rentang prediksi dari residual CV
    model = pabrik_pilih().fit(X_all[cols], y)
    res = residu_cv[nama_pilih]

    # Model respons promo (Poisson): efek promo yang mulus dan bisa dibaca, untuk simulasi strategi
    cols_p = FITUR_SET["Hari+Promo+Gajian"]
    buat_p = lambda: PoissonRegressor(alpha=1e-3, max_iter=5000)
    model_promo = buat_p().fit(X_all[cols_p], y)
    j = cols_p.index("promo")
    rng = np.random.default_rng(42)
    koef = []
    for _ in range(300):  # bootstrap hari untuk rentang ketidakpastian (indikatif)
        ix = rng.integers(0, len(y), len(y))
        koef.append(buat_p().fit(X_all[cols_p].iloc[ix], y.iloc[ix]).coef_[j])
    per10 = lambda k: 100 * (np.exp(np.asarray(k) * 0.10) - 1)
    efek_promo = dict(per10=float(per10(model_promo.coef_[j])),
                      lo=float(np.percentile(per10(koef), 5)), hi=float(np.percentile(per10(koef), 95)))
    print(f"\nEfek promo (+10 poin): {efek_promo['per10']:+.1f}% "
          f"(rentang 90%: {efek_promo['lo']:+.1f}% s/d {efek_promo['hi']:+.1f}%)")
    holdout = pd.DataFrame({
        "Aktual": y.iloc[n_dev:].values,
        "Model terpilih": pred_hold[nama_pilih],
        "Baseline rata-rata per hari": pred_hold["Baseline: rata-rata per hari"],
    }, index=y.index[n_dev:])

    bundle = dict(
        model=model, nama_model=nama_pilih, cara_pilih=cara_pilih, fitur=cols, set_fitur=fs_pilih,
        pakai_cuaca="hujan" in cols,
        tabel_model=tabel, korelasi=korelasi, ablasi_cuaca=ablasi, ablasi_libur=ablasi_libur,
        ringkas_libur=ringkas_libur, holdout=holdout,
        harian=harian, share=share, ekonomi=ekonomi, model_promo=model_promo, cols_promo=cols_p, efek_promo=efek_promo,
        q_lo=float(np.quantile(res, 0.10)), q_hi=float(np.quantile(res, 0.90)),
        rata_promo=float(harian["promo"].mean()),
        lat=LAT, lon=LON, tanggal_terakhir=harian.index.max(),
        dibuat=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
    )
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    joblib.dump(bundle, a.out)
    print(f"\nModel tersimpan di {a.out}")


if __name__ == "__main__":
    main()