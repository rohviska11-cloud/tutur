# tutur. — Pembaruan Website dengan Model WavLM, HuBERT, dan SVM

Website `tutur.` menggunakan GitHub Pages sebagai platform publikasi, sehingga tidak memerlukan server Python untuk menjalankan proses klasifikasi. Pada versi ini, model WavLM dan HuBERT dijalankan langsung di browser menggunakan `onnxruntime-web`. Hasil ekstraksi embedding dari kedua model kemudian digunakan sebagai input untuk klasifikasi SVM.

Model yang digunakan terdiri atas dua skenario berikut.

| Skenario | Model dan konfigurasi | File model |
|---|---|---|
| 1. Status bicara | WavLM-Base+ layer 8 dengan SVM-RBF (C=1) | `wavlm_l8.onnx.part000…`, `svm_speech_status.json/.bin` |
| 2. Tingkat keparahan | HuBERT-Base layer 12 dengan SVM-RBF OvR (C=1) | `hubert_l12.onnx.part000…`, `svm_severity.json/.bin` |

## 1. Ekspor Model dari Google Colab

Ekspor model dilakukan setelah proses pada notebook `TORGO_DATASET_dengan_Bab_IX.ipynb` selesai dijalankan. Embedding WavLM dan HuBERT yang dihasilkan pada tahap sebelumnya digunakan kembali melalui cache.

Tambahkan isi file `colab/sel_ekspor_web_ssl.py` pada bagian akhir notebook, kemudian jalankan sel tersebut.

Proses ekspor menghasilkan beberapa informasi untuk mengevaluasi kesesuaian model ONNX dengan implementasi PyTorch dan hasil notebook.

- **Cosine ONNX vs PyTorch:** nilai yang diharapkan lebih dari 0,99 untuk setiap klip pengujian.
- **Prediksi sama:** persentase kesamaan prediksi antara embedding ONNX di browser dan embedding notebook, dengan target minimal 95%.
- **Ukuran model:** total direktori model diperkirakan sekitar 150–200 MB ketika `QUANTIZE = True`.

Apabila persentase kesamaan prediksi masih jauh di bawah target, nilai `QUANTIZE` dapat diubah menjadi `False`. Pengaturan ini menghasilkan ukuran file yang lebih besar, sekitar tiga kali lipat dari ukuran sebelumnya.

Setelah proses selesai, file `tutur_web_model_ssl.zip` akan diunduh secara otomatis. Arsip tersebut berisi direktori `model/` dan `parity/`.

## 2. Pembaruan File Repository

File hasil ekspor digunakan untuk memperbarui repository GitHub. Beberapa file website juga perlu diperbarui agar dapat menjalankan model ONNX dan SVM.

**File yang diperbarui atau ditambahkan:**

```text
index.html
cek.html
PANDUAN.md
assets/css/style.css
assets/js/app.js
assets/js/worker.js
assets/js/svm.js
assets/js/dsp.js
assets/js/praat.js
assets/js/features.js

model/manifest.json
model/svm_speech_status.json
model/svm_speech_status.bin
model/svm_severity.json
model/svm_severity.bin

model/wavlm_l8.onnx.part000, part001, ...
model/hubert_l12.onnx.part000, part001, ...
```

File `PANDUAN.md` bersifat opsional. Sementara itu, file model Random Forest dari versi sebelumnya sudah tidak digunakan dan dapat dihapus dari repository.

```text
assets/js/forest.js
model/speech_status.json
model/speech_status.bin
model/severity.json
model/severity.bin
```

File ONNX dibagi menjadi beberapa bagian dengan ukuran maksimal sekitar 19 MB per file. Pembagian ini dilakukan agar proses unggah melalui GitHub dapat dilakukan tanpa melewati batas ukuran 25 MB per file. Apabila jumlah file cukup banyak, proses unggah dapat dilakukan dalam beberapa tahap. GitHub membatasi jumlah unggahan melalui web sebanyak 100 file dalam satu kali proses.

Direktori `parity/` digunakan untuk pengujian melalui halaman `cek.html`. Direktori ini dapat diunggah selama proses pemeriksaan dan dihapus kembali setelah pengujian selesai.

## 3. Pengujian Secara Lokal

Sebelum perubahan dipublikasikan, website dapat dijalankan melalui server lokal menggunakan perintah berikut:

```bash
cd torgo-web
python -m http.server 8000
```

Website dapat diakses melalui:

```text
http://localhost:8000
```

Halaman pengujian kesesuaian hasil klasifikasi tersedia pada:

```text
http://localhost:8000/cek.html
```

Halaman `cek.html` membandingkan hasil klasifikasi dari browser dengan hasil Python menggunakan 12 klip yang tersimpan di direktori `parity/`. Hasil pengujian diharapkan menunjukkan kesamaan label pada kolom status dan severity, dengan selisih probabilitas yang relatif kecil.

Pada penggunaan pertama, browser perlu mengunduh file model terlebih dahulu. Persentase unduhan ditampilkan pada tombol klasifikasi. Setelah proses selesai, model disimpan dalam cache browser sehingga tidak perlu diunduh kembali pada penggunaan berikutnya.

## 4. Publikasi melalui GitHub Pages

Jika GitHub Pages sudah aktif, pembaruan dapat dilakukan dengan mengunggah file terbaru ke repository. Website akan diperbarui secara otomatis setelah perubahan berhasil dipublikasikan.

Untuk repository yang baru dibuat, pengaturan publikasi dilakukan melalui menu:

**Settings → Pages → Deploy from a branch → `main` / `(root)`**

Setelah pengaturan disimpan, website dapat diakses kembali melalui alamat GitHub Pages repository.

## 5. Implementasi dan Karakteristik Model

Beberapa hal yang berkaitan dengan implementasi model pada website perlu diperhatikan.

- **Ukuran unduhan:** total model WavLM dan HuBERT berkisar 150–200 MB. Ukuran sebenarnya ditampilkan di bawah tombol klasifikasi. File yang sudah diunduh akan disimpan dalam cache browser.
- **Waktu pemrosesan:** klasifikasi satu rekaman berdurasi tiga detik diperkirakan membutuhkan waktu sekitar 2–8 detik pada laptop dengan CPU satu thread. Perangkat seluler dapat memerlukan waktu lebih lama, terutama jika kapasitas RAM terbatas.
- **Ciri akustik:** nilai F0, HNR, jitter, dan shimmer tetap ditampilkan melalui port Praat. Namun, variabel tersebut hanya digunakan sebagai informasi tambahan dan tidak menjadi input model klasifikasi.
- **Probabilitas klasifikasi:** dihitung menggunakan Platt scaling melalui pengaturan SVC `probability=True`. Penentuan label tetap mengikuti nilai `decision_function`, sebagaimana implementasi `predict` pada notebook.
- **Perbedaan komputasi:** embedding pada notebook dihitung menggunakan GPU dengan presisi campuran (fp16), sedangkan website menggunakan model ONNX terkuantisasi int8. Perbedaan hasil keduanya diperiksa melalui proses evaluasi pada sel ekspor.

## 6. Penanganan Kendala

Beberapa kendala yang mungkin muncul selama penggunaan website beserta penyebabnya disajikan pada tabel berikut.

| Kendala | Penyebab dan penanganan |
|---|---|
| Model belum tersedia | File `model/manifest.json` belum tersedia atau belum berhasil diunggah. |
| Gagal mengunduh bagian ONNX (404) | Salah satu file model belum diunggah atau nama file tidak sesuai dengan `manifest.json`. |
| Proses berhenti pada tahap Menyiapkan model | Perangkat kemungkinan tidak memiliki kapasitas RAM yang cukup. Pengujian dapat dilakukan menggunakan laptop atau PC dengan spesifikasi lebih memadai. |
| Model perlu diunduh kembali | Jalankan ulang sel ekspor agar nilai `versi` pada manifest diperbarui sehingga cache model sebelumnya tidak digunakan. |
| Hasil rekaman berbeda dari data TORGO | Perbedaan dapat muncul karena kondisi perekaman, kualitas mikrofon, lingkungan, dan karakteristik bahasa yang tidak sama dengan data pelatihan. |
