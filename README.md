# Prediksi Penumpang Pesawat Menggunakan LSTM

[Buka notebook di Google Colab](https://colab.research.google.com/drive/1hhjxUYAcRzin5GoomY1MTGWNvlyOKt5u)

## 1. Introduction

LSTM adalah jenis recurrent neural network yang dapat mempelajari hubungan pada data berurutan.
Proyek ini menerapkan LSTM untuk memprediksi jumlah penumpang pesawat bulanan.

## 2. Case Description

Perkiraan jumlah penumpang dapat membantu perencanaan kapasitas penerbangan.
Tujuan proyek ini adalah memprediksi jumlah penumpang satu bulan berikutnya menggunakan
data 12 bulan sebelumnya. Model yang digunakan adalah LSTM dengan 32 hidden units,
diikuti lapisan Linear dengan satu output.

## 3. Data Description

Dataset **AirPassengers** berisi **144 pengamatan bulanan**, dari Januari 1949 sampai
Desember 1960. Jumlah penumpang dinyatakan dalam **ribuan orang**.

| Kolom | Keterangan |
| --- | --- |
| `month` | Bulan pengamatan |
| `passengers` | Jumlah penumpang dalam ribuan orang |

Sumber: [AirPassengers pada dokumentasi R](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html).
Salinan CSV berasal dari [Rdatasets](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/AirPassengers.csv).

![Data penumpang bulanan](results/data.png)

Data tidak memiliki nilai kosong. Pembagiannya mengikuti urutan waktu:

- Train: 1949-1956, sebanyak 96 bulan.
- Validation: 1957-1958, sebanyak 24 bulan.
- Test: 1959-1960, sebanyak 24 bulan.

Normalisasi Min-Max memakai nilai minimum dan maksimum data train saja.
Setiap input berisi 12 bulan sebelumnya, sehingga tersedia 84 sampel train setelah
pembuatan jendela. Validation dan test masing-masing memiliki 24 sampel.

## 4. Performance Analysis

Model dilatih dengan MSE loss, optimizer Adam, dan learning rate 0,01.
Pelatihan berhenti pada epoch 195; bobot terbaik dipilih dari epoch
145 berdasarkan validation loss. Test tidak digunakan untuk memilih bobot.

Hasil evaluasi pada test:

| Model | MAE | RMSE | MAPE |
| --- | ---: | ---: | ---: |
| LSTM | 45.84 | 58.72 | 9.53% |
| Seasonal naive | 47.58 | 49.99 | 10.52% |

MAE dan RMSE memakai satuan ribuan penumpang. Seasonal naive memperkirakan jumlah
penumpang menggunakan nilai bulan yang sama pada tahun sebelumnya.

![Perbandingan prediksi pada data test](results/predictions.png)

LSTM menghasilkan MAE dan MAPE yang sedikit lebih rendah daripada pembanding.
Namun, RMSE LSTM lebih tinggi karena masih ada kesalahan besar, terutama saat
jumlah penumpang mencapai puncak. Jadi, model belum unggul pada semua ukuran evaluasi.

Evaluasi dilakukan **satu bulan ke depan secara bergulir**: setiap prediksi memakai
12 bulan aktual sebelumnya yang sudah tersedia. Model tetap dan tidak dilatih ulang
selama test. Ini bukan prediksi 24 bulan sekaligus dari akhir 1958.
Hasil pada dataset kecil ini belum cukup untuk menyimpulkan performa pada semua kasus.

## 5. Coding

Kode lengkap beserta output terdapat di [LSTM_AirPassengers.ipynb](LSTM_AirPassengers.ipynb).
Urutannya adalah membaca data, membuat grafik, preprocessing, membuat LSTM,
melatih model, lalu mengevaluasi hasilnya.

**Google Colab:** buka [Colab](https://colab.research.google.com/), unggah notebook melalui
**File > Upload notebook**, lalu pilih **Runtime > Run all**. Cukup gunakan CPU.
Dataset diunduh otomatis jika folder data tidak tersedia.

**Lokal:** buka terminal di folder proyek, lalu jalankan:

```bash
python -m pip install -r requirements.txt
python train.py
```

File utama:

```text
LSTM_AirPassengers.ipynb   # notebook tugas praktik
README.md                 # dokumentasi tugas
PANDUAN.md                # cara unggah ke Colab dan GitHub
train.py                  # versi script Python
requirements.txt          # pustaka yang diperlukan
data/air_passengers.csv   # dataset
results/                  # grafik, metrik, prediksi, dan model
```

Notebook telah dieksekusi secara lokal dan outputnya disimpan. Lingkungan pengujian:
Python 3.11.9, PyTorch 2.5.1+cpu,
NumPy 2.4.6, dan pandas 2.2.3, dengan seed 42.
Angka hasil dapat sedikit berbeda saat dijalankan pada lingkungan lain.
