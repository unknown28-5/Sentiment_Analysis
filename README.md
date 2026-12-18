# Analisis Sentimen Ulasan Aplikasi Duolingo (Google Play Store)

Project akhir mata kuliah **Text Mining dan Natural Language Processing** (Semester Ganjil 2026/2027).
Membangun pipeline NLP untuk mengklasifikasikan sentimen ulasan berbahasa Indonesia dengan **TF-IDF + Naive Bayes / SVM**, memvalidasi label dari rating dengan penilaian manual, dan menganalisis keluhan dominan.

> **Penulis:** Allesandro (22210130) — Program Studi Teknik Informatika, UNIMA

## Ringkasan hasil

| Item | Hasil |
|---|---|
| Data akhir | 1.327 ulasan (768 positif, 559 negatif) |
| Naive Bayes, data uji (n = 266) | accuracy 0,880, F1-macro 0,877 |
| SVM (LinearSVC), data uji | accuracy 0,872, F1-macro 0,871 |
| Cross-validation 5 lipatan (F1-macro) | Naive Bayes 0,846, SVM 0,832 |
| Kecocokan label rating vs penilaian manual | 93,4% (184 dari 197 ulasan); putaran pertama tanpa rating: 90,2% (175 dari 194) |
| Evaluasi pada label manual (F1-macro) | Naive Bayes 0,865, SVM 0,867 |

Selisih Naive Bayes dan SVM kecil, jadi keduanya sebaiknya dianggap setara pada data ini. Detail dan keterbatasan ada di laporan.

## Struktur repository

```
.
├── notebooks/
│   ├── 01_Scraping_Ulasan.ipynb          # pengambilan ulasan (google-play-scraper)
│   ├── 02_Preprocessing_Data_Duolingo.ipynb   # gabung, bersihkan, beri label
│   └── 03_Training_Model_Sentimen.ipynb  # TF-IDF, Naive Bayes vs SVM, evaluasi, label manual
├── data/
│   ├── hasil_scraper_duolingo_gabungan.csv   # data mentah (tanpa username, ID dianonimkan)
│   ├── data_duolingo_bersih.csv              # hasil preprocessing + label
│   └── sampel_label_manual.csv               # 200 ulasan, penilaian manual
├── model/
│   └── model_sentimen.pkl                    # pipeline terlatih (TF-IDF + model terbaik)
├── laporan/
│   └── Laporan_Project_Akhir.pdf
├── requirements.txt
└── README.md
```

## Cara menjalankan (Google Colab)

1. Unggah notebook dan file data ke Colab.
2. Jalankan notebook berurutan: `01` (opsional, hasil scraping sudah tersedia), `02`, lalu `03`.
3. Untuk memakai model tersimpan:

```python
import joblib
model = joblib.load('model/model_sentimen.pkl')
# teks baru HARUS melewati fungsi preprocess yang sama seperti di notebook 03
print(model.predict([preprocess("Aplikasinya seru, streak bikin semangat")]))   # 1 = positif, 0 = negatif
```

## Metode singkat

- **Data:** ulasan Duolingo (`com.duolingo`) dari Google Play, bahasa dan negara Indonesia; 1.000 ulasan terbaru + 600 ulasan bintang 1-2, rentang 22 Agustus - 26 November 2026.
- **Label:** bintang 4-5 positif, 1-2 negatif, 3 dibuang. Divalidasi dengan 197 label manual (dua putaran penilaian).
- **Preprocessing:** pembersihan, normalisasi kata tidak baku, tokenisasi (NLTK), stopword tanpa negasi, stemming Sastrawi.
- **Fitur dan model:** TF-IDF unigram+bigram (`min_df=2`, `max_df=0.95`), MultinomialNB dan LinearSVC dalam `Pipeline` scikit-learn, split 80:20 berstrata.

## Keterbatasan

Label berasal dari rating (label lemah); ulasan negatif diambil per rating sehingga proporsi data tidak mewakili distribusi asli; ulasan positif hanya mencakup 21-25 November 2026; emoji dibuang; model Transformer tidak diuji.

## Etika data

Hanya teks ulasan publik yang digunakan. Nama pengguna dibuang dan ID ulasan diganti nomor urut. Gunakan data ini hanya untuk keperluan akademik dan patuhi ketentuan layanan Google Play.

## Referensi dan pustaka

scikit-learn, pandas, NLTK, Sastrawi, google-play-scraper. Daftar pustaka lengkap ada di laporan.
