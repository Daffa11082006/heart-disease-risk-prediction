# Analysis Decisions Log

- Dataset: Heart Failure Prediction Dataset (fedesoriano, Kaggle, 2021), 918 baris x 12 kolom gabungan 5 dataset UCI tanpa duplikat.
- Data handling: data/raw/heart.csv disimpan read-only (chmod 444), tidak di-commit ke Git, diverifikasi dengan metadata/checksums.sha256.
- Leakage prevention: train_test_split (test_size=0.2, stratify=y, random_state=42) dilakukan sebelum StandardScaler dan OneHotEncoder di dalam sklearn Pipeline.
- Model comparison: membandingkan Logistic Regression (Accuracy 0.8859, ROC-AUC 0.9299) dan Random Forest (Accuracy 0.9022, ROC-AUC 0.9331); parameter disimpan di config/config.yaml.
- Reporting: laporan HTML dibuat otomatis dengan Quarto (reports/heart-disease-report.qmd) menggunakan embed-resources: true.
