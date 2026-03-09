"""
03 - Model Eğitimi
Yıldırım Tahmini Seminer Bildiri Projesi
"""
import pandas as pd
import numpy as np
import os
import pickle
import json
import warnings
import sys

warnings.filterwarnings('ignore')

# ============================================================
# Yollar
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Gerekli Kütüphaneler
# ============================================================
print("=" * 60)
print("KÜTÜPHANE KONTROLÜ")
print("=" * 60)

from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score, RandomizedSearchCV)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)
print("  sklearn: OK")

# XGBoost
try:
    import xgboost as xgb
    XGB_OK = True
    print("  xgboost: OK")
except ImportError:
    XGB_OK = False
    print("  xgboost: BULUNAMADI - pip install xgboost ile kurulabilir")

# LightGBM
try:
    import lightgbm as lgb
    LGB_OK = True
    print("  lightgbm: OK")
except ImportError:
    LGB_OK = False
    print("  lightgbm: BULUNAMADI - pip install lightgbm ile kurulabilir")

# SMOTE
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_OK = True
    print("  imbalanced-learn (SMOTE): OK")
except ImportError:
    SMOTE_OK = False
    print("  imbalanced-learn (SMOTE): BULUNAMADI - pip install imbalanced-learn ile kurulabilir")

np.random.seed(42)

# ============================================================
# 1. Veri Yükleme
# ============================================================
print("\n" + "=" * 60)
print("1. VERİ YÜKLEME")
print("=" * 60)

data_path = os.path.join(DATA_DIR, 'model_veri_seti.pkl')
with open(data_path, 'rb') as f:
    data = pickle.load(f)

df = data['df']
ozellik_cols = data['ozellik_cols']
hedef = data['hedef']

X = df[ozellik_cols].values
y = df[hedef].values

print(f"X boyutu: {X.shape}")
print(f"y boyutu: {y.shape}")
print(f"Pozitif oran: {y.mean()*100:.1f}%")

# ============================================================
# 2. Train-Test Bölme
# ============================================================
print("\n" + "=" * 60)
print("2. TRAIN-TEST BÖLME")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Eğitim: {X_train.shape[0]} örnek (pozitif: {y_train.mean()*100:.1f}%)")
print(f"Test: {X_test.shape[0]} örnek (pozitif: {y_test.mean()*100:.1f}%)")

# Ölçeklendirme (LR için)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# 3. Model Tanımları
# ============================================================
print("\n" + "=" * 60)
print("3. MODEL EĞİTİMİ")
print("=" * 60)

def degerlendir(model, X_tr, X_te, y_tr, y_te, model_adi, scaled=False):
    """Model eğitip değerlendirir, sonuçları döner."""
    if scaled:
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        y_proba = model.predict_proba(X_te)[:, 1]
    else:
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        y_proba = model.predict_proba(X_te)[:, 1]

    sonuc = {
        'accuracy': accuracy_score(y_te, y_pred),
        'precision': precision_score(y_te, y_pred, zero_division=0),
        'recall': recall_score(y_te, y_pred, zero_division=0),
        'f1': f1_score(y_te, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_te, y_proba),
    }

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    if scaled:
        cv_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring='roc_auc')
    else:
        cv_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring='roc_auc')
    sonuc['cv_auc_mean'] = cv_scores.mean()
    sonuc['cv_auc_std'] = cv_scores.std()

    print(f"\n--- {model_adi} ---")
    print(f"  Accuracy:  {sonuc['accuracy']:.4f}")
    print(f"  Precision: {sonuc['precision']:.4f}")
    print(f"  Recall:    {sonuc['recall']:.4f}")
    print(f"  F1:        {sonuc['f1']:.4f}")
    print(f"  AUC-ROC:   {sonuc['roc_auc']:.4f}")
    print(f"  CV AUC:    {sonuc['cv_auc_mean']:.4f} ± {sonuc['cv_auc_std']:.4f}")

    # ROC eğrisi verileri
    fpr, tpr, _ = roc_curve(y_te, y_proba)

    return sonuc, model, y_pred, y_proba, fpr, tpr

# Sonuçları saklayacak sözlükler
tum_sonuclar = {}
tum_modeller = {}
tum_roc = {}
tum_predictions = {}

# ----- 3.1 Lojistik Regresyon -----
print("\n[1/5] Lojistik Regresyon eğitiliyor...")
lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced', C=1.0)
sonuc, model, y_pred, y_proba, fpr, tpr = degerlendir(
    lr, X_train_scaled, X_test_scaled, y_train, y_test, "Lojistik Regresyon", scaled=True
)
tum_sonuclar['Lojistik Regresyon'] = sonuc
tum_modeller['Lojistik Regresyon'] = model
tum_roc['Lojistik Regresyon'] = (fpr, tpr)
tum_predictions['Lojistik Regresyon'] = (y_pred, y_proba)

# ----- 3.2 Random Forest -----
print("\n[2/5] Random Forest eğitiliyor...")
rf = RandomForestClassifier(
    n_estimators=200, max_depth=12, min_samples_split=5, min_samples_leaf=2,
    class_weight='balanced', random_state=42, n_jobs=-1
)
sonuc, model, y_pred, y_proba, fpr, tpr = degerlendir(
    rf, X_train, X_test, y_train, y_test, "Random Forest"
)
tum_sonuclar['Random Forest'] = sonuc
tum_modeller['Random Forest'] = model
tum_roc['Random Forest'] = (fpr, tpr)
tum_predictions['Random Forest'] = (y_pred, y_proba)

# ----- 3.3 Gradient Boosting -----
print("\n[3/5] Gradient Boosting eğitiliyor...")
gb = GradientBoostingClassifier(
    n_estimators=200, max_depth=5, learning_rate=0.1,
    min_samples_split=10, min_samples_leaf=5,
    subsample=0.8, random_state=42
)
sonuc, model, y_pred, y_proba, fpr, tpr = degerlendir(
    gb, X_train, X_test, y_train, y_test, "Gradient Boosting"
)
tum_sonuclar['Gradient Boosting'] = sonuc
tum_modeller['Gradient Boosting'] = model
tum_roc['Gradient Boosting'] = (fpr, tpr)
tum_predictions['Gradient Boosting'] = (y_pred, y_proba)

# ----- 3.4 XGBoost -----
if XGB_OK:
    print("\n[4/5] XGBoost eğitiliyor...")
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        scale_pos_weight=scale_pos, subsample=0.8, colsample_bytree=0.8,
        random_state=42, use_label_encoder=False, eval_metric='logloss',
        verbosity=0
    )
    sonuc, model, y_pred, y_proba, fpr, tpr = degerlendir(
        xgb_model, X_train, X_test, y_train, y_test, "XGBoost"
    )
    tum_sonuclar['XGBoost'] = sonuc
    tum_modeller['XGBoost'] = model
    tum_roc['XGBoost'] = (fpr, tpr)
    tum_predictions['XGBoost'] = (y_pred, y_proba)
else:
    print("\n[4/5] XGBoost ATLANDI (kütüphane yüklü değil)")

# ----- 3.5 LightGBM -----
if LGB_OK:
    print("\n[5/5] LightGBM eğitiliyor...")
    lgb_model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        class_weight='balanced', subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbose=-1
    )
    sonuc, model, y_pred, y_proba, fpr, tpr = degerlendir(
        lgb_model, X_train, X_test, y_train, y_test, "LightGBM"
    )
    tum_sonuclar['LightGBM'] = sonuc
    tum_modeller['LightGBM'] = model
    tum_roc['LightGBM'] = (fpr, tpr)
    tum_predictions['LightGBM'] = (y_pred, y_proba)
else:
    print("\n[5/5] LightGBM ATLANDI (kütüphane yüklü değil)")

# ============================================================
# 4. SMOTE Denemeleri (en iyi model ile)
# ============================================================
if SMOTE_OK:
    print("\n" + "=" * 60)
    print("4. SMOTE DENEMESİ")
    print("=" * 60)

    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    X_train_smote_scaled = scaler.fit_transform(X_train_smote)

    print(f"SMOTE sonrası eğitim seti: {X_train_smote.shape[0]} örnek")
    print(f"  Pozitif: {(y_train_smote == 1).sum()}, Negatif: {(y_train_smote == 0).sum()}")

    # SMOTE + Random Forest
    rf_smote = RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_split=5, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    )
    sonuc, model, y_pred, y_proba, fpr, tpr = degerlendir(
        rf_smote, X_train_smote, X_test, y_train_smote, y_test, "RF + SMOTE"
    )
    tum_sonuclar['RF + SMOTE'] = sonuc
    tum_modeller['RF + SMOTE'] = model
    tum_roc['RF + SMOTE'] = (fpr, tpr)
    tum_predictions['RF + SMOTE'] = (y_pred, y_proba)

# ============================================================
# 5. Hiperparametre Optimizasyonu (En İyi Model)
# ============================================================
print("\n" + "=" * 60)
print("5. HİPERPARAMETRE OPTİMİZASYONU")
print("=" * 60)

# En iyi modeli bul (AUC'ye göre)
en_iyi_model_adi = max(tum_sonuclar, key=lambda k: tum_sonuclar[k]['roc_auc'])
print(f"En iyi model (AUC): {en_iyi_model_adi} ({tum_sonuclar[en_iyi_model_adi]['roc_auc']:.4f})")

# Random Forest hiperparametre optimizasyonu
print("\nRandom Forest hiperparametre araması...")
rf_param_dist = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [6, 8, 10, 12, 15, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None],
    'class_weight': ['balanced', 'balanced_subsample']
}

rf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions=rf_param_dist,
    n_iter=50, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring='roc_auc', random_state=42, n_jobs=-1, verbose=0
)
rf_search.fit(X_train, y_train)

print(f"En iyi parametreler: {rf_search.best_params_}")
print(f"En iyi CV AUC: {rf_search.best_score_:.4f}")

# Optimize edilmiş RF sonuçları
rf_opt = rf_search.best_estimator_
y_pred_opt = rf_opt.predict(X_test)
y_proba_opt = rf_opt.predict_proba(X_test)[:, 1]
fpr_opt, tpr_opt, _ = roc_curve(y_test, y_proba_opt)

sonuc_opt = {
    'accuracy': accuracy_score(y_test, y_pred_opt),
    'precision': precision_score(y_test, y_pred_opt, zero_division=0),
    'recall': recall_score(y_test, y_pred_opt, zero_division=0),
    'f1': f1_score(y_test, y_pred_opt, zero_division=0),
    'roc_auc': roc_auc_score(y_test, y_proba_opt),
    'cv_auc_mean': rf_search.best_score_,
    'cv_auc_std': rf_search.cv_results_['std_test_score'][rf_search.best_index_],
}

print(f"\n--- RF Optimized ---")
for k, v in sonuc_opt.items():
    print(f"  {k}: {v:.4f}")

tum_sonuclar['RF Optimized'] = sonuc_opt
tum_modeller['RF Optimized'] = rf_opt
tum_roc['RF Optimized'] = (fpr_opt, tpr_opt)
tum_predictions['RF Optimized'] = (y_pred_opt, y_proba_opt)

# ============================================================
# 6. Sonuçları Kaydetme
# ============================================================
print("\n" + "=" * 60)
print("6. SONUÇLARI KAYDETME")
print("=" * 60)

# Sonuç tablosu
sonuc_df = pd.DataFrame(tum_sonuclar).T
sonuc_df = sonuc_df.round(4)
sonuc_df = sonuc_df.sort_values('roc_auc', ascending=False)

print("\n=== MODEL KARŞILAŞTIRMA TABLOSU ===")
print(sonuc_df.to_string())

# CSV olarak kaydet
csv_path = os.path.join(OUTPUT_DIR, 'model_sonuclari.csv')
sonuc_df.to_csv(csv_path, encoding='utf-8-sig')
print(f"\nSonuçlar kaydedildi: {csv_path}")

# Tüm model verilerini kaydet
all_data = {
    'sonuclar': tum_sonuclar,
    'roc_verileri': tum_roc,
    'predictions': tum_predictions,
    'ozellik_cols': ozellik_cols,
    'y_test': y_test,
    'scaler': scaler,
    'best_params': rf_search.best_params_,
}

# Feature importance (RF Optimized)
if hasattr(rf_opt, 'feature_importances_'):
    fi = pd.Series(rf_opt.feature_importances_, index=ozellik_cols)
    fi = fi.sort_values(ascending=False)
    all_data['feature_importance'] = fi
    print(f"\nEn önemli 15 özellik (RF Optimized):")
    for feat, imp in fi.head(15).items():
        print(f"  {feat:40s}: {imp:.4f}")

pkl_path = os.path.join(OUTPUT_DIR, 'tum_sonuclar.pkl')
with open(pkl_path, 'wb') as f:
    pickle.dump(all_data, f)
print(f"\nTüm sonuçlar kaydedildi: {pkl_path}")

# Modelleri ayrıca kaydet
for model_adi, model in tum_modeller.items():
    model_dosya = model_adi.lower().replace(' ', '_').replace('+', '_') + '.pkl'
    model_path = os.path.join(OUTPUT_DIR, model_dosya)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"  Model kaydedildi: {model_dosya}")

print("\n" + "=" * 60)
print("MODEL EĞİTİMİ TAMAMLANDI!")
print("=" * 60)
