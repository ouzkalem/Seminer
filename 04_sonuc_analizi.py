"""
04 - Sonuç Analizi ve Görselleştirme
Yıldırım Tahmini Seminer Bildiri Projesi
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import os
import pickle
import warnings
from sklearn.metrics import confusion_matrix

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# Yollar
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, "models")
FIG_DIR = os.path.join(SCRIPT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ============================================================
# 1. Veri Yükleme
# ============================================================
print("=" * 60)
print("1. SONUÇLARI YÜKLEME")
print("=" * 60)

with open(os.path.join(MODEL_DIR, 'tum_sonuclar.pkl'), 'rb') as f:
    data = pickle.load(f)

sonuclar = data['sonuclar']
roc_verileri = data['roc_verileri']
predictions = data['predictions']
ozellik_cols = data['ozellik_cols']
y_test = data['y_test']

# Feature importance
fi = data.get('feature_importance', None)

# Sonuç tablosu
sonuc_df = pd.DataFrame(sonuclar).T.round(4)
sonuc_df = sonuc_df.sort_values('roc_auc', ascending=False)

print("\n=== MODEL KARŞILAŞTIRMA TABLOSU ===")
print(sonuc_df.to_string())

# ============================================================
# 2. Model Karşılaştırma Bar Grafiği
# ============================================================
print("\n" + "=" * 60)
print("2. MODEL KARŞILAŞTIRMA GRAFİĞİ")
print("=" * 60)

metrikler = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
metrik_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']

fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(sonuc_df))
width = 0.15
colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']

for i, (met, label) in enumerate(zip(metrikler, metrik_labels)):
    vals = sonuc_df[met].values
    bars = ax.bar(x + i * width, vals, width, label=label, color=colors[i], alpha=0.85)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                f'{val:.2f}', ha='center', va='bottom', fontsize=7, fontweight='bold')

ax.set_xlabel('Model', fontsize=12)
ax.set_ylabel('Skor', fontsize=12)
ax.set_title('Model Performans Karsilastirmasi', fontsize=14, fontweight='bold')
ax.set_xticks(x + width * 2)
ax.set_xticklabels(sonuc_df.index, rotation=30, ha='right', fontsize=9)
ax.legend(loc='lower right', fontsize=9)
ax.set_ylim(0, 1.1)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'model_karsilastirma.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [SAVED] model_karsilastirma.png")

# ============================================================
# 3. ROC Eğrileri
# ============================================================
print("\n" + "=" * 60)
print("3. ROC EĞRİLERİ")
print("=" * 60)

fig, ax = plt.subplots(figsize=(8, 8))
colors_roc = plt.cm.Set1(np.linspace(0, 1, len(roc_verileri)))

for (model_adi, (fpr, tpr)), color in zip(roc_verileri.items(), colors_roc):
    auc_val = sonuclar[model_adi]['roc_auc']
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f'{model_adi} (AUC={auc_val:.3f})')

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Rastgele (AUC=0.500)')
ax.set_xlabel('False Positive Rate (Yanlis Pozitif Orani)', fontsize=12)
ax.set_ylabel('True Positive Rate (Dogru Pozitif Orani)', fontsize=12)
ax.set_title('ROC Egrileri', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
ax.grid(alpha=0.3)
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'roc_egrileri.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [SAVED] roc_egrileri.png")

# ============================================================
# 4. Confusion Matrix'ler
# ============================================================
print("\n" + "=" * 60)
print("4. CONFUSION MATRIX'LER")
print("=" * 60)

n_models = len(predictions)
ncols = min(3, n_models)
nrows = (n_models + ncols - 1) // ncols

fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
if n_models == 1:
    axes = np.array([axes])
axes = axes.flatten()

for i, (model_adi, (y_pred, _)) in enumerate(predictions.items()):
    ax = axes[i]
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Yok (0)', 'Var (1)'],
                yticklabels=['Yok (0)', 'Var (1)'],
                cbar=False)
    auc_val = sonuclar[model_adi]['roc_auc']
    ax.set_title(f'{model_adi}\n(AUC={auc_val:.3f})', fontsize=10, fontweight='bold')
    ax.set_xlabel('Tahmin', fontsize=9)
    ax.set_ylabel('Gercek', fontsize=9)

# Fazla subplot'ları gizle
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Confusion Matrix Karsilastirmasi', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'confusion_matrisler.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [SAVED] confusion_matrisler.png")

# ============================================================
# 5. Feature Importance
# ============================================================
print("\n" + "=" * 60)
print("5. FEATURE IMPORTANCE")
print("=" * 60)

if fi is not None:
    top_n = 20
    fi_top = fi.head(top_n)

    # Kısa isimler
    kisa_isimler = {
        'MAKSIMUM_SICAKLIK': 'Maks Sic.',
        'ORTALAMA_SICAKLIK': 'Ort. Sic.',
        'MINIMUM_SICAKLIK': 'Min. Sic.',
        'ORTALAMA_NEM': 'Ort. Nem',
        'ORTALAMA_BASINC': 'Ort. Basinc',
        'TOPLAM_YAGIS': 'Top. Yagis',
        'ORTALAMA_RUZGAR_HIZI': 'Ort. Ruzgar',
        'MAKS_RUZGAR_HIZI': 'Maks Ruz. Hz.',
        'CIG_NOKTASI': 'Cig Noktasi',
        'CIG_NOKTASI_DEPRESYON': 'Cig Nok. Dep.',
        'SICAKLIK_FARKI': 'Sic. Farki',
        'YAGIS_SICAKLIK': 'Yagis*Sic.',
        'NEM_SICAKLIK': 'Nem*Sic.',
        'BASINC_DEGISIM_1': 'Basinc Deg. 1g',
        'BASINC_DEGISIM_2': 'Basinc Deg. 2g',
        'SICAKLIK_DEGISIM_1': 'Sic. Deg. 1g',
        'SICAKLIK_DEGISIM_2': 'Sic. Deg. 2g',
        'NEM_DEGISIM_1': 'Nem Deg. 1g',
        'AY_SIN': 'Ay (sin)',
        'AY_COS': 'Ay (cos)',
        'GUN_YIL_SIN': 'Yilin Gunu (sin)',
        'GUN_YIL_COS': 'Yilin Gunu (cos)',
        'MEVSIM': 'Mevsim',
        'RUZGAR_YON_SIN': 'Ruz. Yon (sin)',
        'RUZGAR_YON_COS': 'Ruz. Yon (cos)',
        'YAGIS_VAR': 'Yagis Var',
        'SICAK_GUN': 'Sicak Gun',
        'NEMLI_GUN': 'Nemli Gun',
        'SICAK_NEMLI': 'Sicak&Nemli',
    }

    fi_labels = [kisa_isimler.get(f, f.replace('_', ' ')[:25]) for f in fi_top.index]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors_fi = plt.cm.RdYlGn(np.linspace(0.2, 0.8, top_n))[::-1]
    bars = ax.barh(range(top_n), fi_top.values, color=colors_fi, edgecolor='white', linewidth=0.5)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(fi_labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Onem Skoru', fontsize=12)
    ax.set_title(f'En Onemli {top_n} Ozellik (RF Optimized)', fontsize=14, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bar, val in zip(bars, fi_top.values):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2.,
                f'{val:.3f}', va='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'feature_importance.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  [SAVED] feature_importance.png")

    print(f"\nEn önemli {top_n} özellik:")
    for feat, imp in fi_top.items():
        kisa = kisa_isimler.get(feat, feat)
        print(f"  {kisa:30s}: {imp:.4f}")
else:
    print("  Feature importance verisi bulunamadı.")

# ============================================================
# 6. AUC Karşılaştırma (CV ile)
# ============================================================
print("\n" + "=" * 60)
print("6. CV AUC KARŞILAŞTIRMA")
print("=" * 60)

fig, ax = plt.subplots(figsize=(10, 5))
model_adlari = list(sonuc_df.index)
auc_values = [sonuclar[m]['roc_auc'] for m in model_adlari]
cv_auc_values = [sonuclar[m].get('cv_auc_mean', 0) for m in model_adlari]
cv_auc_std = [sonuclar[m].get('cv_auc_std', 0) for m in model_adlari]

x = np.arange(len(model_adlari))
width = 0.35

bars1 = ax.bar(x - width/2, auc_values, width, label='Test AUC', color='#3498db', alpha=0.85)
bars2 = ax.bar(x + width/2, cv_auc_values, width, label='CV AUC (5-fold)', color='#e74c3c', alpha=0.85,
               yerr=cv_auc_std, capsize=3)

for bar, val in zip(bars1, auc_values):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
            f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_ylabel('AUC-ROC', fontsize=12)
ax.set_title('Test AUC vs Cross-Validation AUC', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_adlari, rotation=30, ha='right', fontsize=9)
ax.legend(fontsize=10)
ax.set_ylim(0.5, 1.0)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'auc_karsilastirma.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [SAVED] auc_karsilastirma.png")

# ============================================================
# 7. LaTeX Formatında Sonuç Tablosu
# ============================================================
print("\n" + "=" * 60)
print("7. LATEX SONUÇ TABLOSU")
print("=" * 60)

latex_cols = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'cv_auc_mean']
latex_headers = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'AUC', 'CV AUC']

latex_lines = []
latex_lines.append(r'\begin{table}[h]')
latex_lines.append(r'\centering')
latex_lines.append(r'\caption{Model Performans Karşılaştırması}')
latex_lines.append(r'\label{tab:model_sonuclari}')
latex_lines.append(r'\begin{tabular}{l' + 'c' * len(latex_cols) + r'}')
latex_lines.append(r'\hline')
latex_lines.append(' & '.join(latex_headers) + r' \\')
latex_lines.append(r'\hline')

for model_adi in sonuc_df.index:
    values = [f'{sonuclar[model_adi][col]:.4f}' for col in latex_cols]
    latex_lines.append(f'{model_adi} & ' + ' & '.join(values) + r' \\')

latex_lines.append(r'\hline')
latex_lines.append(r'\end{tabular}')
latex_lines.append(r'\end{table}')

latex_table = '\n'.join(latex_lines)
print(latex_table)

# LaTeX tablosunu dosyaya kaydet
latex_path = os.path.join(FIG_DIR, 'model_tablosu.tex')
with open(latex_path, 'w', encoding='utf-8') as f:
    f.write(latex_table)
print(f"\n  [SAVED] model_tablosu.tex")

# ============================================================
# 8. Özet Rapor
# ============================================================
print("\n" + "=" * 60)
print("8. ÖZET RAPOR")
print("=" * 60)

en_iyi = sonuc_df.index[0]
en_iyi_auc = sonuclar[en_iyi]['roc_auc']
en_iyi_acc = sonuclar[en_iyi]['accuracy']
en_iyi_f1 = sonuclar[en_iyi]['f1']

print(f"\n{'='*50}")
print(f"  EN İYİ MODEL: {en_iyi}")
print(f"  AUC-ROC:      {en_iyi_auc:.4f}")
print(f"  Accuracy:     {en_iyi_acc:.4f}")
print(f"  F1-Score:     {en_iyi_f1:.4f}")
print(f"{'='*50}")

if fi is not None:
    print(f"\n  En önemli 5 özellik:")
    for i, (feat, imp) in enumerate(fi.head(5).items(), 1):
        kisa = kisa_isimler.get(feat, feat)
        print(f"    {i}. {kisa} ({imp:.4f})")

print(f"\n  Oluşturulan görseller ({FIG_DIR}):")
for f_name in os.listdir(FIG_DIR):
    if f_name.endswith('.png') or f_name.endswith('.tex'):
        print(f"    - {f_name}")

print("\n" + "=" * 60)
print("SONUÇ ANALİZİ TAMAMLANDI!")
print("=" * 60)
