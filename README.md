# Enhancing Weight Training Form Error Detection Using 3D-CNN with a Novel Biomechanical Attention Mechanism

## 1. Judul Penelitian

**Enhancing Weight Training Form Error Detection Using 3D-CNN with a Novel Biomechanical Attention Mechanism**

## 2. Deskripsi Singkat Proyek

Repositori ini berisi implementasi *Proof of Concept* (PoC) untuk sistem pengenalan gerakan *weight training* berbasis rangka tubuh (*skeleton-based action recognition*). Pada tahap PoC, sistem melakukan **klasifikasi 3 jenis gerakan**:

- Squat
- Deadlift
- Bench Press

Pipeline yang telah diimplementasikan:

**Video → Ekstraksi Pose (MediaPipe BlazePose) → Preprocessing → 3D-CNN → Klasifikasi**

## 3. Latar Belakang (singkat, akademis)

Pemantauan dan evaluasi teknik latihan beban secara otomatis menjadi topik penting dalam ranah *computer vision* dan *human movement analysis* karena berdampak langsung pada pencegahan cedera serta efisiensi latihan. Salah satu pendekatan yang relatif ringan dan interpretatif adalah merepresentasikan gerak manusia sebagai deret waktu titik-titik rangka (pose keypoints). Dengan merepresentasikan dinamika pose sebagai tensor, model *deep learning* seperti *3D Convolutional Neural Network (3D-CNN)* dapat mempelajari pola spasio-temporal untuk membedakan jenis gerakan.

Pada penelitian ini, tahap awal difokuskan pada validasi pipeline dan baseline klasifikasi gerakan sebagai landasan menuju tujuan utama: **deteksi kesalahan form** dengan mekanisme perhatian biomekanik.

## 4. Tujuan Penelitian

Tujuan umum:

- Mengembangkan sistem yang mampu meningkatkan kemampuan deteksi kesalahan gerakan latihan beban menggunakan 3D-CNN dan mekanisme perhatian biomekanik.

Tujuan tahap PoC (saat ini):

- Memvalidasi pipeline pengolahan data dari video hingga prediksi kelas gerakan.
- Menguji baseline 3D-CNN untuk klasifikasi gerakan squat, deadlift, dan bench press.

## 5. Ruang Lingkup dan Tahapan Saat Ini (PoC)

Tahapan PoC pada repositori ini:

- Menggunakan **dataset sekunder**.
- Label yang tersedia pada PoC adalah **jenis gerakan**, bukan kategori kesalahan.
- Sistem *end-to-end* telah tersedia dari ekstraksi pose hingga pelatihan model klasifikasi.

Di luar cakupan PoC (belum diimplementasikan di repositori ini):

- Deteksi *form error* (mis. *correct vs wrong* atau jenis kesalahan spesifik).
- Mekanisme **biomechanical attention** yang menjadi kontribusi utama penelitian.

## 6. Arsitektur Sistem (Pipeline lengkap)

Alur pemrosesan data yang telah diimplementasikan:

1. **Video** (format: .mp4 / .mov / .MOV)
2. **Keypoints (Pose Extraction)** menggunakan **MediaPipe BlazePose** (33 landmark)
3. **Preprocessing Skeleton**
     - Resampling temporal ke panjang tetap
     - Normalisasi spasial (centering + scaling)
4. **Model 3D-CNN (baseline)**
5. **Output Klasifikasi**: {squat, deadlift, benchpress}

Ringkasnya:

**Video → Keypoints (T, 33, 3) → Preprocessing (64, 33, 3) → 3D-CNN → Prediksi Kelas**

## 7. Dataset

- Jenis dataset: **dataset sekunder** (tahap PoC).
- Kelas:
    - `squat`
    - `deadlift`
    - `benchpress`
- Total data: **122 sampel**.
- Format input awal: video.
- Format input model: data skeleton hasil ekstraksi pose.

## 8. Representasi Data

- Keypoints: **33 joint/landmark** (BlazePose).
- Koordinat: **(x, y, z)**.
- Bentuk tensor:
    - Setelah ekstraksi: **(T, 33, 3)**
    - Setelah preprocessing: **(64, 33, 3)**

Konvensi dimensi:

- `(T, V, C)`
    - `T` = jumlah frame
    - `V` = jumlah joint (33)
    - `C` = kanal koordinat (x, y, z)

## 9. Preprocessing

Preprocessing dilakukan pada data skeleton untuk memastikan konsistensi panjang sekuens dan skala spasial.

Langkah-langkah utama:

1. **Resampling/Interpolasi temporal ke 64 frame**
     - Interpolasi linear.
     - NaN-safe (titik hilang tidak menyebabkan crash).
2. **Normalisasi koordinat (centering + scaling)**
     - Centering berbasis midpoint hip (fallback: rata-rata joint per frame jika perlu).
     - Scaling menggunakan referensi lebar bahu/hip (fallback: standar deviasi global).

Implementasi ada di:

- `src/preprocessing/skeleton_preprocess.py` (`preprocess_skeleton(sequence)`)

## 10. Arsitektur Model (Baseline 3D-CNN)

Model baseline yang tersedia: `Simple3DCNN`.

- Input shape model: **(N, 1, 64, 33, 3)**
    - `N` = batch size
    - Kanal `1` = channel input tunggal
- Komponen utama:
    - 2–3 lapis **Conv3D**
    - **ReLU**
    - **MaxPool3D**
    - **Fully Connected Layer**
- Output: **3 kelas** (logits)

Implementasi ada di:

- `src/models/simple_3d_cnn.py` (`Simple3DCNN`)

## 11. Parameter Training

Konfigurasi pelatihan PoC (baseline):

- Epoch: **10**
- Batch size: **4**
- Optimizer: **Adam**
- Loss: **CrossEntropyLoss**
- Device: **CPU**

Script pelatihan:

- `src/training/train_simple3dcnn.py`

## 12. Hasil Eksperimen (PoC)

Ringkasan hasil PoC:

- Training accuracy: **≈ 95%**
- Validation accuracy: **≈ 87%**

Analisis singkat:

- Selisih akurasi train–validation masih dalam rentang wajar untuk tahap PoC.
- Hasil menunjukkan model baseline mampu mempelajari pola gerakan secara spasio-temporal tanpa indikasi *overfitting* yang sangat berat pada konfigurasi saat ini.

## 13. Struktur Folder Project

Ringkasan struktur folder utama:

- `data/` — video mentah (input awal)
    - `data/raw/benchpress/`, `data/raw/deadlift/`, `data/raw/squat/`
- `data_processed/` — output *pose extraction* per video (format `.npy`, bentuk `(T,33,3)`)
- `data_final/` — output preprocessing final (format `.npy`, bentuk `(64,33,3)`)
- `src/`
    - `src/preprocessing/` — ekstraksi keypoints + preprocessing
    - `src/dataset/` — dataset PyTorch
    - `src/models/` — arsitektur model
    - `src/training/` — training loop
- `results/` — keluaran eksperimen (jika diperlukan untuk penyimpanan hasil)

## 14. Cara Menjalankan Project

### 14.1. Instalasi dependensi

Pastikan Python sudah terpasang. Instal dependensi dasar:

```cmd
pip install -r requirements.txt
```

Catatan: pelatihan model membutuhkan PyTorch. Instal PyTorch sesuai environment Anda.

### 14.2. Ekstraksi keypoints dari video (satu file)

Script:

- `src/preprocessing/extract_blazepose_keypoints.py`

Contoh:

```cmd
python -m src.preprocessing.extract_blazepose_keypoints --video "data\raw\benchpress\bench press_1.mp4" --out "data_processed\benchpress\bench_press_1.npy"
```

### 14.3. Ekstraksi keypoints secara batch (semua video)

Script:

- `src/preprocessing/batch_extract_keypoints.py`

Jalankan:

```cmd
python -m src.preprocessing.batch_extract_keypoints
```

### 14.4. Preprocessing semua skeleton (.npy) ke bentuk tetap (64, 33, 3)

Script:

- `src/preprocessing/batch_preprocess_skeletons.py`

Jalankan:

```cmd
python -m src.preprocessing.batch_preprocess_skeletons
```

### 14.5. Validasi pipeline dataset PyTorch

Script:

- `src/dataset/validate_pipeline.py`

Jalankan:

```cmd
python -m src.dataset.validate_pipeline
```

### 14.6. Training baseline 3D-CNN

Script:

- `src/training/train_simple3dcnn.py`

Jalankan (10 epoch):

```cmd
python -m src.training.train_simple3dcnn --epochs 10 --batch-size 4
```

## 15. Limitasi Saat Ini

Limitasi utama pada tahap PoC:

- Dataset saat ini merepresentasikan **gerakan** (kelas squat/deadlift/benchpress), belum memuat label **kesalahan**.
- Sistem yang tersedia baru mencapai tahap **klasifikasi gerakan**, belum melakukan *form error detection*.
- Mekanisme **biomechanical attention** (kontribusi utama penelitian) **belum diimplementasikan**.

## 16. Rencana Pengembangan Selanjutnya

Rencana pengembangan untuk tahap berikutnya:

1. **Dataset primer**
     - Pengumpulan data gerakan *correct vs wrong* dan/atau jenis kesalahan spesifik.
2. **Implementasi biomechanical attention**
     - Perancangan mekanisme perhatian yang memanfaatkan pengetahuan biomekanik.
3. **Evaluasi model lanjutan**
     - Studi komparasi arsitektur, *ablation study*, serta metrik evaluasi yang relevan untuk deteksi kesalahan.

"# 3dcnn-biomechanical-attention-weight-training" 
