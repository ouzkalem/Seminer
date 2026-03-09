# Yıldırım Tahmini — Seminer Bildiri Projesi

Makine öğrenmesi yöntemleri ile günlük meteorolojik verilerden yıldırım tahmini.

## Sonuçlar

| Model | Accuracy | AUC-ROC | F1 |
|-------|----------|---------|-----|
| **LightGBM** | 0.827 | **0.873** | 0.653 |
| XGBoost | **0.832** | 0.872 | **0.667** |
| Gradient Boosting | 0.829 | 0.871 | 0.611 |
| Lojistik Regresyon | 0.783 | 0.871 | 0.649 |

## Proje Yapısı

```
seminer/
├── 01_veri_analizi.py          # EDA ve görselleştirme
├── 02_ozellik_muhendisligi.py  # 65 özellik türetme
├── 03_model_egitimi.py         # 7 model eğitimi + optimizasyon
├── 04_sonuc_analizi.py         # Sonuç görselleştirme
├── figures/                    # Oluşturulan grafikler
├── models/                     # Eğitilmiş modeller
├── data/                       # İşlenmiş veri seti
└── rapor/
    ├── seminer_bildiri.tex     # LaTeX bildiri
    └── sunum.tex               # Beamer sunum slaytları
```

## Nasıl Çalıştırılır

```bash
python seminer/01_veri_analizi.py
python seminer/02_ozellik_muhendisligi.py
python seminer/03_model_egitimi.py
python seminer/04_sonuc_analizi.py
```

## Gereksinimler

- Python 3.8+
- pandas, numpy, scikit-learn, matplotlib, seaborn
- xgboost, lightgbm, imbalanced-learn

## Veri Seti

Yüksekova (17920) meteoroloji istasyonu, 2015–2025, 3.920 günlük gözlem.
