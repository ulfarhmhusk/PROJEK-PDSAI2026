# PROJEK-PDSAI2026 — Deteksi Kantuk pada Wajah Pengemudi

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-1.0.20-5C3EE8?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Demo%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet%20%2F%20Haar-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

> **Evaluasi Adaptasi Vision Transformer Berbasis WGAP–ECPE dan GA-CNN pada Deteksi Kantuk Pengemudi: Studi Ablasi, Fusi Terkalibrasi, dan Ketahanan Gangguan**

Repositori ini berisi kode pelatihan, evaluasi eksperimen, laporan ilmiah, serta aplikasi inferensi lokal berbasis **Streamlit** untuk proyek mata kuliah **Pemrograman Data Sains dan AI (PDSAI) 2026**, kategori **Computer Vision**.

---

## 👥 Anggota Kelompok — Kelompok 9

| Nama | NIM | Program Studi |
| :--- | :---: | :--- |
| **Ulfa Rahmah** | `260820701100006` | Magister Kecerdasan Buatan, Universitas Syiah Kuala |
| **Akrimah Usri** | `2308107010009` | Magister Kecerdasan Buatan, Universitas Syiah Kuala |

---

## 📌 Ringkasan Penelitian

Proyek ini mengadaptasi arsitektur **Vision Transformer (ViT)** dua aliran berbasis *Weighted Global Average Pooling* (**WGAP**) dan *Enhanced Conditional Positional Encoding* (**ECPE**) dari Pazandeh & Fatemizadeh (2025) ke domain deteksi kantuk pengemudi pada dataset Jebraeily dkk. (2024), lalu membandingkannya secara berpasangan terhadap **GA-CNN**, empat model CNN berbobot awal (*ResNet50, MobileNetV2, VGG16, GoogLeNet*), serta baseline klasik **HOG-SVM**.

**Poin Utama:**
- **Adaptasi Lintas-Domain & Studi Ablasi ViT:** menguji 5 konfigurasi (`ct`, `ct_gap`, `wgap`, `ct_wgap`, `ct_wgap_ecpe`) untuk mengukur kontribusi tiap modul.
- **Audit Kemiripan Data (`dHash`):** memeriksa jarak Hamming 64-bit antar-split (rata-rata `10,83`; hanya `21` citra atau `1,42%` berjarak `≤ 2`).
- **Fusi Hibrida Multi-Resolusi Terkalibrasi:** menggabungkan jalur lokal **GA-CNN** (`48×48 grayscale`, bobot `0,60`) dan jalur global **ViT** (`224×224 RGB`, bobot `0,40`) dengan *temperature scaling*, ambang validasi (`τ = 0,4052`), serta zona ragu **`PERIKSA ULANG`** (`|s − τ| ≤ 0,08`).
- **Uji Statistik & Ketahanan Gangguan:** *bootstrap* berpasangan dan uji stres pada 4 gangguan visual (`gelap`, `terang`, `blur`, dan `oklusi atas`).
- **Aplikasi Inferensi Lokal (Tanpa Webcam & Tanpa Latih Ulang):** unggah satu foto wajah, deteksi wajah otomatis berlapis (**OpenCV YuNet** & cadangan **Haar Cascade**), pemeriksaan kecerahan, dan visualisasi **peta atensi WGAP**.

---

## 📂 Dataset

1. **Dataset Target (Deteksi Kantuk — Jebraeily dkk., 2024):**  
   🔗 https://www.kaggle.com/datasets/yasharjebraeily/drowsy-detection-dataset  
   Total **7.342 citra wajah** (*grayscale* `48×48`), terdiri atas **3.776** `NATURAL` dan **3.566** `DROWSY` (Latih: `4.694`, Validasi: `1.165`, Uji asli: `1.483`, Uji bersih `dHash`: `1.462`).

---

## 📊 Ringkasan Hasil Eksperimen (`n = 1.483` Citra Uji)

| Model | Ukuran (MB) | Akurasi | Balanced Acc. | FP / FN |
| :--- | :---: | :---: | :---: | :---: |
| **GA-CNN transfer** *(9 seed: 98,90% ± 0,45%)* | **1,15** | 98,85% | 98,88% | 0 / 17 |
| **GA-CNN dari awal** | **1,15** | **99,66%** | **99,67%** | 0 / 5 |
| ResNet50 | 89,99 | 99,66% | 99,67% | 0 / 5 |
| VGG16 | 512,20 | 99,33% | 99,34% | 0 / 10 |
| MobileNetV2 | 8,72 | 99,26% | 99,27% | 0 / 11 |
| HOG-SVM | 11,72 | 91,03% | 91,22% | 0 / 133 |
| ViT `ct_wgap_ecpe` *(Val: 98,97%, ROC-AUC: 0,9896)* | 330,89 | 85,57% | 85,87% | 0 / 214 |
| GoogLeNet | 21,53 | 43,43% | 44,25% | 119 / 720 |
| **Fusi (`0,60 GA-CNN + 0,40 ViT`)** | 332,04 | **98,79%** | **98,81%** | **0 / 18** |

### Uji Ketahanan Gangguan Visual (*Balanced Accuracy*)

| Kondisi Gangguan | GA-CNN transfer | ViT `ct_wgap_ecpe` | Fusi (Hibrida) |
| :--- | :---: | :---: | :---: |
| Gelap | 98,08% | 74,30% | **96,76%** |
| Terang | 98,88% | 80,38% | **98,55%** |
| Blur | 92,80% | 63,41% | **90,69%** |
| Oklusi Bagian Atas | 94,65% | 58,28% | **94,32%** |

---

## 🚀 Cara Menjalankan Aplikasi Demo Lokal (Streamlit)

Aplikasi ini bekerja khusus dengan **unggah foto wajah** 

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Siapkan Bobot Model
Letakkan berkas konfigurasi dan *checkpoint* model hasil pelatihan di folder `demo_kantuk_model/` (atau unggah berkas `paket_model_untuk_demo.zip` langsung dari antarmuka aplikasi):
```text
demo_kantuk_model/
├── konfigurasi_eksperimen.json
└── model/
    ├── a_ga_cnn_transfer.pt
    └── b_ct_wgap_ecpe.pt
```

### 3. Jalankan Aplikasi
```bash
streamlit run app.py
```
Atau di Windows, cukup klik dua kali **`Jalankan_Demo_Streamlit.bat`**.

---

## 📁 Struktur Berkas Utama

```text
PROJEK-PDSAI2026/
├── app.py                              # Antarmuka web lokal Streamlit (unggah foto + peta atensi)
├── model_engine.py                     # Arsitektur GA-CNN, ViT WGAP-ECPE, kalibrasi, fusi, & YuNet
├── Jalankan_Demo_Streamlit.bat         # Skrip peluncur cepat di Windows
├── 1. CODE_PROGRAM_DETEKSI_KANTUK.ipynb# Notebook pelatihan, ablasi, fusi, & evaluasi lengkap
└── paper                               # Naskah LaTeX (IEEEtran) & grafik hasil eksperimen
```

---

## 📚 Referensi Utama

1. Y. Jebraeily, Y. Sharafi, and M. Teshnehlab, *"Driver Drowsiness Detection Based on Convolutional Neural Network Architecture Optimization Using Genetic Algorithm,"* **IEEE Access**, vol. 12, pp. 45709–45726, 2024. DOI: `10.1109/ACCESS.2024.3381999`
2. A. M. Pazandeh and E. Fatemizadeh, *"Enhancing Vision Transformers for Facial Expression Recognition,"* **IEEE Access**, vol. 13, pp. 144689–144698, 2025. DOI: `10.1109/ACCESS.2025.3598917`

---

<p align="center">
  <b>Kelompok 9 · Magister Kecerdasan Buatan · Universitas Syiah Kuala (2026)</b>
</p>
