"""common.py - fungsi yang dipakai bersama oleh train.py dan app.py.

Satu sumber untuk pembuatan fitur supaya fitur saat melatih model dan saat
memprediksi selalu identik (menghindari train/serve skew).
"""
import pandas as pd

NAMA_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

# Kanal penjualan yang dihitung sebagai pesanan online
KANAL_ONLINE = ["gofood", "grabfood", "shopeefood", "tokopedia", "api marketplace", "website"]

DOW = [f"dow_{i}" for i in range(7)]

# Himpunan fitur yang diuji. Urutan = dari yang paling sederhana.
FITUR_SET = {
    "Hari": DOW,
    "Hari+Promo": DOW + ["promo"],
    "Hari+Promo+Gajian": DOW + ["promo", "gajian"],
    "Hari+Promo+Cuaca": DOW + ["promo", "hujan", "suhu"],
}


def buat_fitur(df: pd.DataFrame) -> pd.DataFrame:
    """Bangun matriks fitur dari DataFrame berindeks tanggal.

    Kolom wajib di df: 'promo' (rasio transaksi berpromo 0-1), 'hujan' (mm), 'suhu' (C).
    Semua fitur ini diketahui sebelum harinya (hari, rencana promo, prakiraan cuaca),
    sehingga aman dipakai untuk meramal ke depan.
    """
    idx = pd.DatetimeIndex(df.index)
    x = pd.DataFrame(index=idx)
    for i in range(7):
        x[f"dow_{i}"] = (idx.day_of_week == i).astype(int)
    x["promo"] = df["promo"].astype(float).values
    # Hipotesis tambahan: efek "tanggal gajian" (akhir/awal bulan)
    x["gajian"] = ((idx.day >= 25) | (idx.day <= 2)).astype(int)
    x["hujan"] = df["hujan"].astype(float).values
    x["suhu"] = df["suhu"].astype(float).values
    return x