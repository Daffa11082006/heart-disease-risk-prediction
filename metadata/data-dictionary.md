# Data Dictionary — Heart Failure Prediction Dataset

- **File:** `data/raw/heart.csv`
- **Source:** https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction (curated by `fedesoriano`, September 2021)
- **Origin:** Gabungan 5 dataset UCI (Cleveland: 303, Hungarian: 294, Switzerland: 123, Long Beach VA: 200, Stalog: 270; 272 duplikat dihapus)
- **Dimensions:** 918 baris × 12 kolom (5 kategorikal, 7 numerik/biner)

| Kolom | Tipe | Deskripsi | Nilai / Satuan |
|---|---|---|---|
| `Age` | Numeric (`int64`) | Usia pasien | Tahun |
| `Sex` | Categorical (`object`) | Jenis kelamin | `M`: Male, `F`: Female |
| `ChestPainType` | Categorical (`object`) | Tipe nyeri dada | `TA`, `ATA`, `NAP`, `ASY` |
| `RestingBP` | Numeric (`int64`) | Tekanan darah saat istirahat | mm Hg |
| `Cholesterol` | Numeric (`int64`) | Kolesterol serum | mg/dL (tertulis mm/dl di kartu data Kaggle) |
| `FastingBS` | Binary (`int64`) | Gula darah puasa | `1`: > 120 mg/dL, `0`: lainnya |
| `RestingECG` | Categorical (`object`) | Hasil EKG istirahat | 3 kategori (mis. `Normal`, `ST`) |
| `MaxHR` | Numeric (`int64`) | Detak jantung maksimum tercapai | 60–202 bpm |
| `ExerciseAngina` | Categorical (`object`) | Angina akibat olahraga | `Y`: Yes, `N`: No |
| `Oldpeak` | Numeric (`float64`) | Depresi segmen ST (oldpeak) | Numerik |
| `ST_Slope` | Categorical (`object`) | Kemiringan segmen ST puncak olahraga | `Up`, `Flat`, `Down` |
| `HeartDisease` | Target (`int64`) | Kelas output | `1`: penyakit jantung, `0`: normal |
