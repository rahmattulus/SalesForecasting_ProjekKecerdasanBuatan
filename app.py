"""app.py - Aplikasi Streamlit untuk Sales Forecasting UMKM.

Jalankan:  streamlit run app.py   (setelah python train.py)
"""
import datetime as dt
import os

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

from common import NAMA_HARI, buat_fitur

BUNDLE_PATH = "model/bundle.joblib"

st.set_page_config(page_title="Perkiraan penjualan UMKM", page_icon="📈", layout="wide")


@st.cache_resource
def muat_bundle(path):
    return joblib.load(path)


@st.cache_data(ttl=3600)
def prakiraan_cuaca(lat, lon):
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params=dict(latitude=lat, longitude=lon, daily="temperature_2m_mean,precipitation_sum",
                    timezone="Asia/Jakarta", forecast_days=16),
        timeout=15,
    )
    r.raise_for_status()
    j = r.json()["daily"]
    return pd.DataFrame({"tanggal": pd.to_datetime(j["time"]), "suhu": j["temperature_2m_mean"],
                         "hujan": j["precipitation_sum"]}).set_index("tanggal")


if not os.path.exists(BUNDLE_PATH):
    st.error("Model belum ada. Jalankan `python train.py` dulu untuk membuat model/bundle.joblib.")
    st.stop()

b = muat_bundle(BUNDLE_PATH)
harian = b["harian"]

st.title("Perkiraan penjualan UMKM")
st.caption(f"Model: {b['nama_model']} · dilatih {b['dibuat']} · data sampai "
           f"{b['tanggal_terakhir']:%d %b %Y}")

tab_prediksi, tab_evaluasi, tab_cuaca, tab_metode = st.tabs(
    ["Prediksi", "Evaluasi model", "Uji hipotesis cuaca", "Data dan metode"])

# ------------------------------------------------------------------ Prediksi
with tab_prediksi:
    c1, c2 = st.columns(2)
    mulai = c1.date_input("Mulai tanggal", value=dt.date.today())
    n_hari = c2.slider("Jumlah hari yang diperkirakan", 1, 14, 7)

    tanggal = pd.date_range(mulai, periods=n_hari, freq="D")
    st.markdown("**Rencana promo per hari** (persen transaksi yang memakai diskon)")
    default_promo = int(0)
    tabel_promo = pd.DataFrame({
        "Tanggal": tanggal.strftime("%d %b %Y"),
        "Hari": [NAMA_HARI[d.day_of_week] for d in tanggal],
        "Promo (%)": [default_promo] * n_hari,
    })
    promo_edit = st.data_editor(
        tabel_promo, hide_index=True, disabled=["Tanggal", "Hari"],
        column_config={"Promo (%)": st.column_config.NumberColumn(min_value=0, max_value=100, step=5)},
        key=f"promo_{mulai}_{n_hari}",
    )

    masa_depan = pd.DataFrame(index=tanggal)
    masa_depan["promo"] = promo_edit["Promo (%)"].astype(float).values / 100
    masa_depan["hujan"] = float(harian["hujan"].mean())
    masa_depan["suhu"] = float(harian["suhu"].mean())

    if b["pakai_cuaca"]:
        try:
            cuaca = prakiraan_cuaca(b["lat"], b["lon"])
            ada = masa_depan.index.intersection(cuaca.index)
            masa_depan.loc[ada, ["hujan", "suhu"]] = cuaca.loc[ada, ["hujan", "suhu"]].values
            if len(ada) < len(masa_depan):
                st.warning("Prakiraan cuaca hanya tersedia 16 hari ke depan. Tanggal di luar itu "
                           "memakai rata-rata historis.")
        except Exception as e:  # jaringan/API gagal
            st.warning(f"Prakiraan cuaca gagal diambil ({e}). Memakai rata-rata historis.")

    X = buat_fitur(masa_depan)[b["fitur"]]
    pred = np.clip(b["model"].predict(X), 0, None)
    rendah = np.clip(pred + b["q_lo"], 0, None)
    tinggi = np.clip(pred + b["q_hi"], 0, None)

    hasil = pd.DataFrame({
        "Tanggal": tanggal.strftime("%d %b %Y"),
        "Hari": [NAMA_HARI[d.day_of_week] for d in tanggal],
        "Perkiraan (porsi)": np.round(pred).astype(int),
        "Rentang 80%": [f"{lo:.0f} - {hi:.0f}" for lo, hi in zip(rendah, tinggi)],
        "Saran stok": np.ceil(tinggi).astype(int),
    })

    m1, m2, m3 = st.columns(3)
    m1.metric("Total perkiraan", f"{pred.sum():.0f} porsi")
    m2.metric("Rata-rata per hari", f"{pred.mean():.1f} porsi")
    m3.metric("Total saran stok", f"{np.ceil(tinggi).sum():.0f} porsi")

    st.dataframe(hasil, hide_index=True)
    st.line_chart(pd.DataFrame({"Batas bawah": rendah, "Perkiraan": pred, "Batas atas": tinggi},
                               index=tanggal))
    st.caption("Saran stok memakai batas atas rentang 80%, jadi stok cukup pada sekitar 9 dari 10 hari. "
               "Turunkan stok bila produk cepat basi.")

    st.subheader("Rincian per produk")
    pilih = st.selectbox("Pilih tanggal", options=list(range(n_hari)),
                         format_func=lambda i: f"{hasil.loc[i, 'Tanggal']} ({hasil.loc[i, 'Hari']})")
    share = b["share"]
    rinci = pd.DataFrame({
        "Produk": share.index,
        "Porsi penjualan (%)": (share.values * 100).round(1),
        "Perkiraan": (share.values * pred[pilih]).round(1),
        "Saran stok": np.ceil(share.values * tinggi[pilih]).astype(int),
    })
    st.dataframe(rinci, hide_index=True)
    st.caption("Rincian memakai proporsi penjualan historis tiap produk. Ketepatannya lebih rendah "
               "daripada total harian karena penjualan per produk sangat sedikit per hari.")

# ------------------------------------------------------------------ Evaluasi
with tab_evaluasi:
    st.subheader("Perbandingan model")
    st.write("Setiap model dinilai dengan validasi berurutan waktu (data latih selalu lebih awal dari "
             "data uji) dan holdout 20% hari terakhir yang tidak dipakai untuk memilih model. "
             "MAE adalah rata-rata selisih absolut dalam porsi per hari. Makin kecil makin baik.")
    t = b["tabel_model"].drop(columns="Fitur")
    st.dataframe(t.style.format({"MAE CV": "{:.2f}", "SD CV": "{:.2f}", "MAE holdout": "{:.2f}",
                                 "RMSE holdout": "{:.2f}", "WAPE holdout (%)": "{:.1f}"}),
                 hide_index=True)
    if b.get("cara_pilih") == "dipilih manual":
        st.write("Model dipilih manual berdasarkan hasil validasi (MAE CV dan holdout terbaik) dan "
                 "hasil uji hipotesis. Selisih antar model teratas kecil dibanding variasi antar fold.")
    else:
        st.write("Model dipilih dengan aturan satu standar error: dari model yang akurasinya setara "
                 "dengan yang terbaik, dipakai yang paling sederhana.")

    st.subheader("Aktual vs prediksi pada holdout")
    st.line_chart(b["holdout"])

    base = t.loc[t["Model"] == "Baseline: rata-rata", "MAE holdout"].iloc[0]
    sel = t.loc[t["Dipilih"] == "Ya", "MAE holdout"].iloc[0]
    st.info(f"Pada holdout, galat model terpilih {sel:.2f} porsi/hari dibanding {base:.2f} untuk baseline "
            f"rata-rata saja ({100 * (base - sel) / base:.1f}% lebih baik).")

# ------------------------------------------------------------------ Hipotesis cuaca
with tab_cuaca:
    st.subheader("Apakah cuaca memengaruhi penjualan?")
    st.write("Hipotesis awal: hujan dan suhu memengaruhi penjualan. Diuji dengan korelasi Spearman pada "
             "total penjualan harian dan jumlah pesanan online, lalu dengan membandingkan akurasi "
             "model sebelum dan sesudah cuaca ditambahkan.")
    k = b["korelasi"]
    st.dataframe(k.style.format({"r (total)": "{:+.2f}", "p (total)": "{:.3f}",
                                 "r (online)": "{:+.2f}", "p (online)": "{:.3f}"}),
                 hide_index=True)
    st.dataframe(b["ablasi_cuaca"].style.format({"MAE tanpa cuaca": "{:.3f}", "MAE dengan cuaca": "{:.3f}",
                                                 "Perubahan (%)": "{:+.1f}"}),
                 hide_index=True)

    cuaca_sig = k[k["Faktor"].isin(["Curah hujan", "Suhu rata-rata"]) & (k["p (total)"] < 0.05)]
    if cuaca_sig.empty:
        st.success("Kesimpulan: pada data ini tidak ada bukti bahwa curah hujan atau suhu memengaruhi "
                   "penjualan (semua p > 0,05, dan menambah cuaca tidak menurunkan galat model). "
                   "Karena itu cuaca tidak dipakai dalam prediksi.")
    else:
        st.success("Kesimpulan: ada hubungan signifikan untuk " + ", ".join(cuaca_sig["Faktor"]) +
                   ". Lihat tabel di atas untuk arah dan kekuatannya.")

    g1, g2 = st.columns(2)
    g1.markdown("**Curah hujan vs total penjualan harian**")
    g1.scatter_chart(harian, x="hujan", y="total")
    g2.markdown("**Suhu vs total penjualan harian**")
    g2.scatter_chart(harian, x="suhu", y="total")
    st.caption("Batasan: cuaca hanya satu titik koordinat untuk seluruh Jabodetabek dan hanya satu tahun. "
               "Hasil negatif berlaku untuk dataset ini, bukan bukti umum bahwa cuaca tidak berpengaruh.")

# ------------------------------------------------------------------ Metode
with tab_metode:
    st.markdown(f"""
**Alur data**
1. Hanya transaksi berstatus *Selesai* yang dihitung (pembatalan dan refund dibuang).
2. Penjualan dijumlahkan per hari. Hari tanpa transaksi dihitung 0.
3. Fitur yang dipakai hanya yang diketahui sebelum harinya: hari dalam seminggu, rencana promo, tanggal gajian, dan prakiraan cuaca.
4. Model dibandingkan dengan baseline memakai validasi berurutan waktu, bukan pembagian acak, agar data masa depan tidak bocor ke data latih.

**Fitur terpilih:** {b['set_fitur']}  
**Pakai cuaca di prediksi:** {"ya" if b['pakai_cuaca'] else "tidak"}

**Keterbatasan**
- Data hanya satu tahun dan sekitar 5 transaksi per hari, jadi prediksi bersifat perkiraan kasar.
- Rincian per produk memakai proporsi historis, bukan model terpisah.
- Rentang 80% dihitung dari galat historis model dan bisa meleset bila pola usaha berubah.
""")