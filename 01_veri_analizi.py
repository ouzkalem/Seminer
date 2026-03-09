"""
01 - Veri Analizi ve Keşifsel Veri Analizi (EDA)
Yıldırım Tahmini Seminer Bildiri Projesi
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import os
import warnings
import re

warnings.filterwarnings('ignore')

# Türkçe karakter desteği
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# Yollar
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = r"C:\Users\USER\OneDrive\Desktop\final.xlsx"
FIG_DIR = os.path.join(SCRIPT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ============================================================
# 1. Veri Yükleme
# ============================================================
print("=" * 60)
print("1. VERİ YÜKLEME")
print("=" * 60)

df = pd.read_excel(DATA_FILE)
print(f"Veri seti boyutu: {df.shape}")
print(f"Sütunlar: {df.columns.tolist()}")
print(f"\nVeri tipleri:\n{df.dtypes}")
print(f"\nİlk 5 satır:")
print(df.head())

# ============================================================
# 2. Temel İstatistikler
# ============================================================
print("\n" + "=" * 60)
print("2. TEMEL İSTATİSTİKLER")
print("=" * 60)

print(f"\nİstasyon: {df['ISTASYON_ADI'].iloc[0]} (No: {df['ISTASYON_NO'].iloc[0]})")
print(f"Tarih aralığı: {df['DATE'].min()} — {df['DATE'].max()}")
print(f"Toplam gün sayısı: {len(df)}")

# Eksik değer kontrolü
print(f"\nEksik değerler:")
null_counts = df.isnull().sum()
for col, cnt in null_counts.items():
    if cnt > 0:
        print(f"  {col}: {cnt} ({cnt/len(df)*100:.1f}%)")
    else:
        print(f"  {col}: 0")

print(f"\nTemel istatistikler:")
print(df.describe().round(2))

# ============================================================
# 3. Hedef Değişken Analizi
# ============================================================
print("\n" + "=" * 60)
print("3. HEDEF DEĞİŞKEN ANALİZİ")
print("=" * 60)

target_dist = df['VAR_MI'].value_counts()
print(f"Sınıf dağılımı:")
print(f"  Yıldırım YOK (0): {target_dist[0]} ({target_dist[0]/len(df)*100:.1f}%)")
print(f"  Yıldırım VAR (1): {target_dist[1]} ({target_dist[1]/len(df)*100:.1f}%)")
print(f"  Dengesizlik oranı: 1:{target_dist[0]/target_dist[1]:.1f}")

# Sınıf dağılımı grafiği
fig, ax = plt.subplots(figsize=(6, 4))
colors = ['#2ecc71', '#e74c3c']
bars = ax.bar(['Yildirim Yok (0)', 'Yildirim Var (1)'],
              [target_dist[0], target_dist[1]],
              color=colors, edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, [target_dist[0], target_dist[1]]):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 20,
            f'{val}\n(%{val/len(df)*100:.1f})',
            ha='center', va='bottom', fontweight='bold', fontsize=11)
ax.set_title('Hedef Degisken Dagilimi (VAR_MI)', fontsize=14, fontweight='bold')
ax.set_ylabel('Gun Sayisi', fontsize=12)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'sinif_dagilimi.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [SAVED] sinif_dagilimi.png")

# ============================================================
# 4. Rüzgar Sütununu Ayrıştırma
# ============================================================
print("\n" + "=" * 60)
print("4. RÜZGAR SÜTUNU AYRIŞTIRMA")
print("=" * 60)

def parse_wind(val):
    """'SE 5.0' gibi bir değeri yön ve hız olarak ayrıştırır."""
    if pd.isna(val):
        return np.nan, np.nan
    val_str = str(val).strip()
    match = re.match(r'([A-Za-z]+)\s+([\d.]+)', val_str)
    if match:
        return match.group(1), float(match.group(2))
    return np.nan, np.nan

wind_directions = {
    'N': 0, 'NNE': 22.5, 'NE': 45, 'ENE': 67.5,
    'E': 90, 'ESE': 112.5, 'SE': 135, 'SSE': 157.5,
    'S': 180, 'SSW': 202.5, 'SW': 225, 'WSW': 247.5,
    'W': 270, 'WNW': 292.5, 'NW': 315, 'NNW': 337.5
}

wind_parsed = df['MAKSIMUM_RUZGAR_YONU_VE_HIZI'].apply(parse_wind)
df['RUZGAR_YON'] = wind_parsed.apply(lambda x: x[0])
df['MAKS_RUZGAR_HIZI'] = wind_parsed.apply(lambda x: x[1])
df['RUZGAR_YON_DERECE'] = df['RUZGAR_YON'].map(wind_directions)
df['RUZGAR_YON_SIN'] = np.sin(np.radians(df['RUZGAR_YON_DERECE']))
df['RUZGAR_YON_COS'] = np.cos(np.radians(df['RUZGAR_YON_DERECE']))

print(f"Rüzgar yönü dağılımı:")
print(df['RUZGAR_YON'].value_counts().head(10))
print(f"\nMaks rüzgar hızı istatistikleri:")
print(df['MAKS_RUZGAR_HIZI'].describe().round(2))

# ============================================================
# 5. Mevsimsel Analiz
# ============================================================
print("\n" + "=" * 60)
print("5. MEVSİMSEL ANALİZ")
print("=" * 60)

df['AY'] = df['DATE'].dt.month
df['YIL'] = df['DATE'].dt.year
df['MEVSIM'] = df['AY'].map({
    12: 'Kis', 1: 'Kis', 2: 'Kis',
    3: 'Ilkbahar', 4: 'Ilkbahar', 5: 'Ilkbahar',
    6: 'Yaz', 7: 'Yaz', 8: 'Yaz',
    9: 'Sonbahar', 10: 'Sonbahar', 11: 'Sonbahar'
})

monthly_lightning = df.groupby('AY')['VAR_MI'].agg(['sum', 'count'])
monthly_lightning['oran'] = monthly_lightning['sum'] / monthly_lightning['count'] * 100

print("Aylık yıldırım oranları:")
ay_isimleri = {1:'Oca', 2:'Sub', 3:'Mar', 4:'Nis', 5:'May', 6:'Haz',
               7:'Tem', 8:'Agu', 9:'Eyl', 10:'Eki', 11:'Kas', 12:'Ara'}
for ay, row in monthly_lightning.iterrows():
    print(f"  {ay_isimleri.get(ay, ay):3s}: {row['sum']:3.0f}/{row['count']:3.0f} gün (%{row['oran']:.1f})")

# Aylık yıldırım oranı grafiği
fig, ax = plt.subplots(figsize=(10, 5))
months = list(range(1, 13))
rates = [monthly_lightning.loc[m, 'oran'] if m in monthly_lightning.index else 0 for m in months]
month_labels = [ay_isimleri[m] for m in months]

bar_colors = ['#3498db' if r < 20 else '#f39c12' if r < 40 else '#e74c3c' for r in rates]
bars = ax.bar(month_labels, rates, color=bar_colors, edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, rates):
    if val > 0:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                f'%{val:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.set_title('Aylik Yildirim Orani', fontsize=14, fontweight='bold')
ax.set_ylabel('Yildirim Orani (%)', fontsize=12)
ax.set_xlabel('Ay', fontsize=12)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'aylik_yildirim_orani.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [SAVED] aylik_yildirim_orani.png")

# ============================================================
# 6. Korelasyon Analizi
# ============================================================
print("\n" + "=" * 60)
print("6. KORELASYON ANALİZİ")
print("=" * 60)

numerik_cols = ['MAKSIMUM_SICAKLIK', 'ORTALAMA_RUZGAR_HIZI', 'ORTALAMA_BASINC',
                'TOPLAM_YAGIS', 'ORTALAMA_SICAKLIK', 'ORTALAMA_NEM',
                'MINIMUM_SICAKLIK', 'MAKS_RUZGAR_HIZI', 'VAR_MI']

kor_matris = df[numerik_cols].corr()

print("Hedef değişkenle korelasyonlar (VAR_MI):")
kor_hedef = kor_matris['VAR_MI'].drop('VAR_MI').sort_values(ascending=False)
for feat, corr in kor_hedef.items():
    print(f"  {feat:30s}: {corr:+.4f}")

# Korelasyon heatmap
fig, ax = plt.subplots(figsize=(10, 8))
kisaltmalar = {
    'MAKSIMUM_SICAKLIK': 'Maks Sic.',
    'ORTALAMA_RUZGAR_HIZI': 'Ort. Ruzgar',
    'ORTALAMA_BASINC': 'Ort. Basinc',
    'TOPLAM_YAGIS': 'Top. Yagis',
    'ORTALAMA_SICAKLIK': 'Ort. Sic.',
    'ORTALAMA_NEM': 'Ort. Nem',
    'MINIMUM_SICAKLIK': 'Min. Sic.',
    'MAKS_RUZGAR_HIZI': 'Maks Ruz. Hz.',
    'VAR_MI': 'VAR_MI'
}
labels = [kisaltmalar.get(c, c) for c in numerik_cols]

mask = np.triu(np.ones_like(kor_matris, dtype=bool))
sns.heatmap(kor_matris, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            xticklabels=labels, yticklabels=labels, ax=ax,
            square=True, linewidths=0.5, vmin=-1, vmax=1)
ax.set_title('Korelasyon Matrisi', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'korelasyon_matrisi.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [SAVED] korelasyon_matrisi.png")

# ============================================================
# 7. Özellik Dağılımları (yıldırım var/yok karşılaştırması)
# ============================================================
print("\n" + "=" * 60)
print("7. ÖZELLİK DAĞILIMLARI")
print("=" * 60)

ozellik_cols = ['MAKSIMUM_SICAKLIK', 'ORTALAMA_SICAKLIK', 'MINIMUM_SICAKLIK',
                'ORTALAMA_NEM', 'ORTALAMA_BASINC', 'TOPLAM_YAGIS',
                'ORTALAMA_RUZGAR_HIZI', 'MAKS_RUZGAR_HIZI']

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()

for i, col in enumerate(ozellik_cols):
    ax = axes[i]
    df[df['VAR_MI'] == 0][col].hist(bins=30, alpha=0.6, ax=ax, color='#2ecc71', label='Yok', density=True)
    df[df['VAR_MI'] == 1][col].hist(bins=30, alpha=0.6, ax=ax, color='#e74c3c', label='Var', density=True)
    kisa_ad = kisaltmalar.get(col, col)
    ax.set_title(kisa_ad, fontsize=10, fontweight='bold')
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.suptitle('Ozellik Dagilimlari: Yildirim Var vs Yok', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'ozellik_dagilimlari.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [SAVED] ozellik_dagilimlari.png")

# ============================================================
# 8. Yıllık Trend
# ============================================================
print("\n" + "=" * 60)
print("8. YILLIK TREND")
print("=" * 60)

yillik = df.groupby('YIL')['VAR_MI'].agg(['sum', 'count'])
yillik['oran'] = yillik['sum'] / yillik['count'] * 100

fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.bar(yillik.index, yillik['sum'], color='#e74c3c', alpha=0.7, label='Yildirim Gun Sayisi')
ax1.set_xlabel('Yil', fontsize=12)
ax1.set_ylabel('Yildirimli Gun Sayisi', fontsize=12, color='#e74c3c')
ax1.tick_params(axis='y', labelcolor='#e74c3c')

ax2 = ax1.twinx()
ax2.plot(yillik.index, yillik['oran'], 'o-', color='#3498db', linewidth=2, markersize=6, label='Oran (%)')
ax2.set_ylabel('Yildirim Orani (%)', fontsize=12, color='#3498db')
ax2.tick_params(axis='y', labelcolor='#3498db')

ax1.set_title('Yillik Yildirim Trendi', fontsize=14, fontweight='bold')
ax1.spines['top'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'yillik_trend.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  [SAVED] yillik_trend.png")

print("\n" + "=" * 60)
print("EDA TAMAMLANDI!")
print(f"Tüm görseller {FIG_DIR} klasörüne kaydedildi.")
print("=" * 60)
