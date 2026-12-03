# Perkiraan penjualan UMKM

## Menjalankan
```
pip install -r requirements.txt
pip install "kagglehub[pandas-datasets]"      # hanya untuk training

python train.py                               # tarik data Kaggle + cuaca, latih, simpan model/bundle.joblib
python train.py --csv transaksi.csv           # atau pakai CSV lokal
streamlit run app.py
```
Jika `cuaca_jakarta_2025_openmeteo.csv` (kolom Tanggal, Suhu_Rata, Curah_Hujan) ada di folder ini,
train.py memakainya; kalau tidak, cuaca ditarik dari Open-Meteo lalu disimpan.

## Berkas
- `common.py` : pembuatan fitur (dipakai bersama agar latih dan prediksi identik)
- `train.py`  : data harian, uji hipotesis, validasi time series, pilih model, simpan bundle
- `app.py`    : antarmuka Streamlit (Prediksi, Evaluasi model, Uji hipotesis cuaca, Data dan metode)

## Deploy ke Streamlit Community Cloud
Push semua berkas termasuk `model/bundle.joblib` ke GitHub, lalu pilih `app.py` sebagai main file.
Versi scikit-learn di requirements harus sama dengan saat training agar model terbaca.
