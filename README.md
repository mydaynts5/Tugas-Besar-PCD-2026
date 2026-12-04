# RAMM.py · FaceFilter Studio

Implementasi Filter Wajah Alami Menggunakan Kombinasi CLAHE, Bilateral Filter, dan Unsharp Masking Berbasis Segmentasi Kulit pada Ruang Warna YCbCr.

Tugas Besar Pengolahan Citra Digital (IF25-40410)  
Semester Ganjil 2026/2027 · Program Studi Teknik Informatika  
Institut Teknologi Sumatera (ITERA)  
Dosen Pengampu: Mohamad Idris, S.Si., M.Sc. (Kelas RB)

---

## Anggota Kelompok RAMM.py

| No | NIM | Nama | Peran |
|:---:|:---:|:---|:---|
| 1 | 123140074 | Mekar Cendra Narwastu | Project Lead & Evaluation & QA Analyst |
| 2 | 123140032 | Arrauf Setiawan Muhammad Jabar | Data Engineer & Annotator |
| 3 | 123140037 | M. Reyshandi | Computer Vision Engineer |
| 4 | 123140076 | Mei Disti Ayuningtias | Application Engineer |

---

## Deskripsi Singkat

Sistem ini mengimplementasikan filter wajah alami berbasis pengolahan citra digital klasik tanpa model *black-box*:
1. **Konversi Ruang Warna YCbCr:** Memisahkan informasi luminansi (Y) dan krominansi (Cb, Cr).
2. **Perbaikan Pencahayaan Adaptif:** Koreksi Gamma otomatis untuk kondisi gelap/silau diikuti CLAHE pada kanal Y.
3. **Segmentasi Kulit & Face ROI:** Deteksi wajah (Haar Cascade / Classical Fallback), thresholding Cb-Cr dengan fallback adaptif, operasi morfologi (open/close), dan Gaussian feathering.
4. **Bilateral Filtering & Alpha Blending:** Menghaluskan noda kulit secara *edge-preserving* hanya pada area masker kulit.
5. **Cored Unsharp Masking:** Mempertajam area fitur non-kulit (mata, alis, bibir) menggunakan *Mask_Sharp* dan *coring threshold* untuk meredam noise.

---

## Struktur Direktori

```text
ramm.py-face-filter/
│
├── .gitignore
├── requirements.txt
├── README.md
├── metadata.csv
├── evaluate.py
├── app.py
│
├── src/
│   ├── __init__.py
│   └── pipeline.py
│
├── data/
│   ├── samples/
│   └── ground_truth/
│
└── output_evaluasi_v2/
```

---

## Dataset

Dataset sekunder yang digunakan adalah subset 1.000 citra dari **CelebAMask-HQ** (200 citra *tuning*, 800 citra *uji*). Pada repositori ini disertakan 5 citra sampel untuk demonstrasi cepat, sedangkan dataset lengkap tersedia di tautan berikut:  
- **Sumber Kaggle:** [CelebAMask-HQ](https://www.kaggle.com/datasets/ipythonx/celebamaskhq)  
- **Dataset & Ground Truth Kelompok:** `[Tautan Google Drive Dataset]`

---

## Instalasi

Pastikan Python 3.9+ sudah terpasang, lalu jalankan perintah berikut:

```bash
pip install -r requirements.txt
```

---

## Penggunaan

### 1. Menjalankan Aplikasi Demo Studio (Streamlit)

```bash
python -m streamlit run app.py
```
Aplikasi dapat diakses melalui browser pada alamat `http://localhost:8501`.

### 2. Menjalankan Evaluasi Batch dan Metrik

Pastikan seluruh citra dan masker ground truth sudah ditempatkan pada `data/samples/` dan `data/ground_truth/`, lalu jalankan:

```bash
python evaluate.py --metadata metadata.csv --img-dir data/samples --mask-dir data/ground_truth
```
Atau lewati fase grid-search tuning dengan menambahkan `--skip-tuning`:
```bash
python evaluate.py --metadata metadata.csv --img-dir data/samples --mask-dir data/ground_truth --skip-tuning
```
Hasil evaluasi (`best_params.json`, `ringkasan_per_skenario.csv`, `ringkasan_per_cahaya.csv`, dan `hasil_detail_uji.csv`) tersimpan pada folder `output_evaluasi_v2/`.

---

## Ringkasan Skenario Evaluasi

| Skenario | Deskripsi |
| :--- | :--- |
| **Baseline** | Global Histogram Equalization + Gaussian Blur pada seluruh citra RGB (tanpa segmentasi kulit) |
| **Metode Usulan** | Pipeline penuh: YCbCr + Gamma + CLAHE + Masking Kulit (Face ROI) + Bilateral Filter + Cored Unsharp Masking |
| **Ablasi 1** | Metode usulan tanpa perbaikan pencahayaan (tanpa CLAHE & Gamma) |
| **Ablasi 2** | Metode usulan tanpa segmentasi kulit (Bilateral Filter global pada seluruh wajah) |
| **Ablasi 3** | Metode usulan tanpa penajaman Cored Unsharp Masking |
| **Ablasi 4** | Metode usulan diterapkan langsung pada ruang warna RGB (tanpa pemisahan YCbCr) |

---

## Tautan Berkas Proyek

- **Laporan Akhir (PDF):** `[Tautan Google Drive Laporan]`
- **Video Demonstrasi Sistem:** `[Tautan YouTube / Google Drive Video]`
- **Slide Presentasi:** `[Tautan Google Drive Slide]`