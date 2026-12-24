# Waste Classification: Organik vs Anorganik

Model deep learning yang menilai apakah sampah pada sebuah foto **organik** atau **anorganik**, menunjukkan area foto yang dipakainya, dan mengatakan "ragu" bila tidak cukup yakin.

> **Demo live:** https://capstone-waste-image-classification.streamlit.app/

---

## Proyek ini tentang apa?

Pemilahan sampah sering gagal di langkah pertama: orang tidak yakin suatu sampah masuk ke tempat yang mana. Proyek ini menjawab empat pertanyaan:

1. **Dapatkah satu foto** membedakan sampah organik dari sampah yang dapat didaur ulang?
2. **Apa yang benar-benar membantu:** *transfer learning*, kepala yang lebih rumit, atau *fine-tuning*?
3. **Kapan model sebaiknya menjawab "ragu"** daripada memberi saran yang salah?
4. **Seberapa tahan** model terhadap foto yang gelap, buram, atau beresolusi rendah?

## Mengapa pendekatannya begini?

| Keputusan | Alasan |
|---|---|
| **Pembersihan berdasarkan isi gambar** | Nama berkas yang berbeda tidak menjamin gambarnya berbeda. Gambar latih yang juga muncul di data uji dibuang. |
| **Piksel tetap 0-255** | EfficientNetB0 di Keras sudah menormalkan input. Membagi dengan 255 lagi berarti menormalkan dua kali, dan pengaruhnya diukur di notebook. |
| **Tiap konfigurasi diulang 3 seed** | Selisih kecil antar-konfigurasi bisa saja hanya kebetulan. |
| **CNN dari nol sebagai pembanding** | Mengukur nilai tambah *transfer learning* yang sebenarnya. |
| **Selang kepercayaan bootstrap** | Menunjukkan ketidakpastian hasil, bukan hanya satu angka. |
| **Kalibrasi dan jawaban "ragu"** | Probabilitas baru berguna bagi pengguna bila sesuai dengan akurasi sebenarnya. |
| **Uji ketahanan** | Data uji berisi gambar web yang rapi, sedangkan pengguna memotret seadanya. |

## Data

*Waste Classification Data* (Sashaank Sekar, Kaggle, CC BY-SA 4.0): gambar hasil pencarian web dalam dua kelas, `O` (organik) dan `R` (*recyclable*, di sini disebut anorganik). Data tidak disertakan di repositori. Notebook mengunduhnya otomatis.

## Hasil

Dievaluasi pada 2.513 gambar uji yang tidak dipakai untuk memilih model:

| Metrik | EfficientNetB0 (fine-tuning) | 95% CI | Backbone beku | CNN dari nol |
|---|---|---|---|---|
| Akurasi | **88,8%** | 87,6 - 90,0% | 84,6% | 90,7% |
| ROC-AUC | **0,988** | 0,984 - 0,991 | 0,980 | 0,964 |
| Recall organik | **99,1%** | 98,6 - 99,6% | 98,1% | 94,2% |
| Recall anorganik | **75,8%** | 73,3 - 78,1% | 67,6% | 86,2% |

Fine-tuning dipilih karena terbaik pada data validasi (akurasi 96,7%). Pada data uji, akurasinya turun dan CNN dari nol sedikit lebih akurat pada ambang 0,5, meskipun ROC-AUC-nya lebih rendah. Pilihan model sengaja tidak diubah setelah melihat data uji.

![Evaluasi](images/evaluation.png)

### Pengaruh normalisasi ganda dan susunan kepala

Membagi piksel dengan 255 sebelum EfficientNetB0 menurunkan akurasi validasi dari 95,0% menjadi 79,2% (kepala linear) dan dari 95,7% menjadi 50,9% (kepala attention). Pada input yang benar, selisih antar-kepala hanya sekitar 0,7 poin.

![Perbandingan kepala](images/head_comparison.png)

### Kapan model menjawab "ragu"

Pada ambang keyakinan 0,70, model menjawab 88,5% gambar uji dengan akurasi 93,1%. Target 98% tercapai pada validasi, tetapi tidak pada data uji.

![Prediksi selektif](images/selective.png)

### Ketahanan terhadap foto berkualitas rendah

Akurasi pada 1.000 gambar uji relatif stabil untuk foto gelap, terang, buram, dan beresolusi rendah (86,9% sampai 89,5%, dibanding 88,0% pada gambar asli). Bintik (noise) paling merusak: akurasi turun menjadi 76,6%.

![Ketahanan](images/robustness.png)

### Area yang dipakai model

Pada contoh organik, model melihat bendanya. Pada sebagian contoh anorganik, model ikut memakai latar putih, yang umum pada foto produk di dataset ini.

![Grad-CAM](images/gradcam.png)

## Aplikasi demo

- **Satu foto:** pilih contoh, unggah, atau pakai kamera, lalu lihat hasil, keyakinan, dan Grad-CAM.
- **Banyak foto:** unggah hingga 50 foto dan unduh hasilnya sebagai CSV.
- **Ambang keyakinan** dapat diubah di panel samping.

## Struktur repositori

```
.
├── Waste_Classification.ipynb     # analisis lengkap: data → model → evaluasi → Grad-CAM
├── app.py                         # aplikasi demo Streamlit
├── waste_model.py                 # pra-pemrosesan, prediksi, Grad-CAM (dipakai notebook dan aplikasi)
├── requirements.txt               # dependensi aplikasi (versi disematkan)
├── data/                          # data sementara (tidak ikut Git)
├── models/
│   ├── waste_classifier.keras     # model terlatih
│   └── meta.json                  # temperature, ambang keyakinan, metrik uji, latensi
├── samples/                       # gambar contoh untuk demo
└── images/                        # gambar untuk README
```

## Cara menjalankan

Gunakan Python 3.12.

```bash
git clone https://github.com/Chrisimana/waste-image-classification.git
cd waste-image-classification
python -m venv .venv
.venv\Scripts\activate            # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

**Menjalankan ulang analisis:** buka notebook di Google Colab, pilih GPU T4, lalu **Run all**. Sel terakhir mengunduh `hasil_waste.zip`. Ekstrak isinya ke folder repositori ini.

**Deploy ke Streamlit Community Cloud:** buka [share.streamlit.io](https://share.streamlit.io), pilih repositori ini dengan *Main file path* `app.py`, pilih **Python 3.12** pada *Advanced settings*, lalu *Deploy*.

## Keterbatasan

- **Hanya dua kelas:** foto yang bukan sampah tetap diberi salah satu label atau "ragu".
- **"Anorganik" berarti *recyclable*:** kelas ini tidak mencakup semua sampah anorganik.
- **Gambar web, bukan foto lapangan:** gangguan buatan hanya mendekati kondisi foto ponsel yang sebenarnya.
- **Label dari pencarian web** dapat mengandung kesalahan, termasuk di data uji.
- **Benda anorganik berwarna cerah** seperti sedotan dan hiasan kertas sering dikira organik (recall anorganik 75,8%).
- **Akurasi turun dari 96,7% (validasi) ke 88,8% (uji)**, sehingga hasil pada foto pengguna bisa lebih rendah lagi.

## Kredit

- Berawal dari proyek capstone tim **CC26-PRU464**, Coding Camp powered by DBS Foundation (Juni 2026, nama repositori sebelumnya: `capstone-cc26-pru464`).
- Versi saat ini (Desember 2026) dikembangkan ulang secara mandiri oleh Christian Imanuel Admojo, mencakup analisis, evaluasi model, dan aplikasi demo.
- Dataset: *Waste Classification Data* (Sashaank Sekar, Kaggle, CC BY-SA 4.0).
- Library: TensorFlow, Keras, scikit-learn, Streamlit.

## Lisensi

Kode pada repositori ini berlisensi [MIT](LICENSE.md). Model dilatih sendiri dalam proyek ini, tetapi pemakaiannya tetap mengikuti ketentuan sumber data yang digunakan.
