"""
02 - Özellik Mühendisliği
Yıldırım Tahmini Seminer Bildiri Projesi
"""
import pandas as pd
import numpy as np
import os
import re
import warnings
import pickle

warnings.filterwarnings('ignore')

# ============================================================
# Yollar
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = r"C:\Users\USER\OneDrive\Desktop\final.xlsx"
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. Veri Yükleme
# ============================================================
print("=" * 60)
print("1. VERİ YÜKLEME")
print("=" * 60)

df = pd.read_excel(DATA_FILE)
df = df.sort_values('DATE').reset_index(drop=True)
print(f"Ham veri: {df.shape}")

# ============================================================
# 2. Rüzgar Ayrıştırma
# ============================================================
print("\n" + "=" * 60)
print("2. RÜZGAR AYRIŞTIRMA")
print("=" * 60)

wind_directions = {
    'N': 0, 'NNE': 22.5, 'NE': 45, 'ENE': 67.5,
    'E': 90, 'ESE': 112.5, 'SE': 135, 'SSE': 157.5,
    'S': 180, 'SSW': 202.5, 'SW': 225, 'WSW': 247.5,
    'W': 270, 'WNW': 292.5, 'NW': 315, 'NNW': 337.5
}

def parse_wind(val):
    if pd.isna(val):
        return np.nan, np.nan
    match = re.match(r'([A-Za-z]+)\s+([\d.]+)', str(val).strip())
    if match:
        return match.group(1), float(match.group(2))
    return np.nan, np.nan

wind_parsed = df['MAKSIMUM_RUZGAR_YONU_VE_HIZI'].apply(parse_wind)
df['MAKS_RUZGAR_HIZI'] = wind_parsed.apply(lambda x: x[1])
df['RUZGAR_YON'] = wind_parsed.apply(lambda x: x[0])
df['RUZGAR_YON_DERECE'] = df['RUZGAR_YON'].map(wind_directions)
df['RUZGAR_YON_SIN'] = np.sin(np.radians(df['RUZGAR_YON_DERECE']))
df['RUZGAR_YON_COS'] = np.cos(np.radians(df['RUZGAR_YON_DERECE']))

print(f"Rüzgar hızı: min={df['MAKS_RUZGAR_HIZI'].min()}, max={df['MAKS_RUZGAR_HIZI'].max()}")
print(f"Rüzgar yön NaN: {df['RUZGAR_YON_DERECE'].isna().sum()}")

# ============================================================
# 3. Çiğ Noktası (Dew Point) Hesaplama
# ============================================================
print("\n" + "=" * 60)
print("3. ÇİĞ NOKTASI HESAPLAMA")
print("=" * 60)

def cig_noktasi(T, RH):
    """
    Magnus formülü ile çiğ noktası hesaplama.
    T: Sıcaklık (°C), RH: Bağıl nem (%)
    """
    a = 17.27
    b = 237.7
    gamma = (a * T) / (b + T) + np.log(RH / 100.0)
    Td = (b * gamma) / (a - gamma)
    return Td

df['CIG_NOKTASI'] = cig_noktasi(df['ORTALAMA_SICAKLIK'], df['ORTALAMA_NEM'])
df['CIG_NOKTASI_DEPRESYON'] = df['ORTALAMA_SICAKLIK'] - df['CIG_NOKTASI']

print(f"Çiğ noktası: min={df['CIG_NOKTASI'].min():.1f}, max={df['CIG_NOKTASI'].max():.1f}, ort={df['CIG_NOKTASI'].mean():.1f}")
print(f"Çiğ noktası depresyonu: ort={df['CIG_NOKTASI_DEPRESYON'].mean():.1f}")

# ============================================================
# 4. Türetilmiş Özellikler
# ============================================================
print("\n" + "=" * 60)
print("4. TÜRETİLMİŞ ÖZELLİKLER")
print("=" * 60)

# Sıcaklık farkı (diurnal range) — atmosferik kararsızlık göstergesi
df['SICAKLIK_FARKI'] = df['MAKSIMUM_SICAKLIK'] - df['MINIMUM_SICAKLIK']

# Yağış-Sıcaklık etkileşimi
df['YAGIS_SICAKLIK'] = df['TOPLAM_YAGIS'] * df['ORTALAMA_SICAKLIK']

# Nem-Sıcaklık etkileşimi
df['NEM_SICAKLIK'] = df['ORTALAMA_NEM'] * df['ORTALAMA_SICAKLIK']

# Yağış var/yok (binary)
df['YAGIS_VAR'] = (df['TOPLAM_YAGIS'] > 0).astype(int)

# Sıcak gün mü? (ort sıcaklık > medyan)
df['SICAK_GUN'] = (df['ORTALAMA_SICAKLIK'] > df['ORTALAMA_SICAKLIK'].median()).astype(int)

# Nemli gün mü? (nem > medyan)
df['NEMLI_GUN'] = (df['ORTALAMA_NEM'] > df['ORTALAMA_NEM'].median()).astype(int)

# Sıcak VE nemli (yıldırım potansiyeli yüksek)
df['SICAK_NEMLI'] = (df['SICAK_GUN'] & df['NEMLI_GUN']).astype(int)

print("Türetilmiş özellikler eklendi:")
print(f"  SICAKLIK_FARKI: ort={df['SICAKLIK_FARKI'].mean():.1f}")
print(f"  YAGIS_SICAKLIK: ort={df['YAGIS_SICAKLIK'].mean():.1f}")
print(f"  NEM_SICAKLIK: ort={df['NEM_SICAKLIK'].mean():.1f}")
print(f"  YAGIS_VAR: {df['YAGIS_VAR'].sum()} gün")
print(f"  SICAK_NEMLI: {df['SICAK_NEMLI'].sum()} gün")

# ============================================================
# 5. Mevsimsel / Zamansal Özellikler
# ============================================================
print("\n" + "=" * 60)
print("5. MEVSİMSEL ÖZELLİKLER")
print("=" * 60)

df['AY'] = df['DATE'].dt.month
df['GUN'] = df['DATE'].dt.day
df['YIL'] = df['DATE'].dt.year
df['HAFTANIN_GUNU'] = df['DATE'].dt.dayofweek
df['YILIN_GUNU'] = df['DATE'].dt.dayofyear

# Döngüsel kodlama
df['AY_SIN'] = np.sin(2 * np.pi * df['AY'] / 12)
df['AY_COS'] = np.cos(2 * np.pi * df['AY'] / 12)
df['GUN_YIL_SIN'] = np.sin(2 * np.pi * df['YILIN_GUNU'] / 365)
df['GUN_YIL_COS'] = np.cos(2 * np.pi * df['YILIN_GUNU'] / 365)

# Mevsim (one-hot yerine ordinal — yıldırım mevsimselliğine göre)
mevsim_map = {12: 0, 1: 0, 2: 0,   # Kış
              3: 1, 4: 1, 5: 1,     # İlkbahar
              6: 2, 7: 2, 8: 2,     # Yaz
              9: 3, 10: 3, 11: 3}   # Sonbahar
df['MEVSIM'] = df['AY'].map(mevsim_map)

print("Mevsimsel özellikler eklendi")

# ============================================================
# 6. Lag (Gecikme) Özellikleri
# ============================================================
print("\n" + "=" * 60)
print("6. LAG ÖZELLİKLERİ")
print("=" * 60)

lag_cols = ['ORTALAMA_SICAKLIK', 'ORTALAMA_NEM', 'ORTALAMA_BASINC',
            'TOPLAM_YAGIS', 'ORTALAMA_RUZGAR_HIZI', 'CIG_NOKTASI']
lag_days = [1, 2, 3]

for col in lag_cols:
    for lag in lag_days:
        df[f'{col}_LAG{lag}'] = df[col].shift(lag)

# Basınç değişim hızı
df['BASINC_DEGISIM_1'] = df['ORTALAMA_BASINC'] - df['ORTALAMA_BASINC'].shift(1)
df['BASINC_DEGISIM_2'] = df['ORTALAMA_BASINC'] - df['ORTALAMA_BASINC'].shift(2)

# Sıcaklık değişim hızı
df['SICAKLIK_DEGISIM_1'] = df['ORTALAMA_SICAKLIK'] - df['ORTALAMA_SICAKLIK'].shift(1)
df['SICAKLIK_DEGISIM_2'] = df['ORTALAMA_SICAKLIK'] - df['ORTALAMA_SICAKLIK'].shift(2)

# Nem değişim hızı
df['NEM_DEGISIM_1'] = df['ORTALAMA_NEM'] - df['ORTALAMA_NEM'].shift(1)

print(f"Lag özellikleri eklendi: {len(lag_cols)} değişken × {len(lag_days)} gün = {len(lag_cols)*len(lag_days)} yeni özellik")
print(f"Değişim hızı özellikleri: BASINC_DEGISIM_1/2, SICAKLIK_DEGISIM_1/2, NEM_DEGISIM_1")

# ============================================================
# 7. Rolling Window İstatistikleri
# ============================================================
print("\n" + "=" * 60)
print("7. ROLLING WINDOW İSTATİSTİKLERİ")
print("=" * 60)

rolling_cols = ['ORTALAMA_SICAKLIK', 'ORTALAMA_NEM', 'ORTALAMA_BASINC', 'TOPLAM_YAGIS']
windows = [3, 7]

for col in rolling_cols:
    for w in windows:
        # Shift(1) ile veri sızıntısını önle
        df[f'{col}_ROLORT_{w}'] = df[col].shift(1).rolling(window=w, min_periods=1).mean()
        df[f'{col}_ROLSTD_{w}'] = df[col].shift(1).rolling(window=w, min_periods=1).std()

# Son 3 ve 7 gündeki toplam yağış
for w in windows:
    df[f'YAGIS_TOPLAM_{w}'] = df['TOPLAM_YAGIS'].shift(1).rolling(window=w, min_periods=1).sum()

print(f"Rolling özellikler eklendi: {len(rolling_cols)} değişken × {len(windows)} pencere × 2 istatistik")

# ============================================================
# 8. Eksik Değer İşleme
# ============================================================
print("\n" + "=" * 60)
print("8. EKSİK DEĞER İŞLEME")
print("=" * 60)

# İlk birkaç satır lag/rolling yüzünden NaN olacak
print(f"NaN satır sayısı (lag/rolling öncesi): {df.isna().any(axis=1).sum()}")

# Lag/rolling NaN'larını sil (ilk 7 gün kaybedilecek)
hedef = 'VAR_MI'
gereksiz_cols = ['ISTASYON_NO', 'ISTASYON_ADI', 'DATE', 'MAKSIMUM_RUZGAR_YONU_VE_HIZI',
                 'RUZGAR_YON', 'RUZGAR_YON_DERECE', 'YILDIRIM', 'YIL', 'GUN',
                 'HAFTANIN_GUNU', 'YILIN_GUNU', 'AY']

# Özellik sütunları
ozellik_cols = [col for col in df.columns if col not in gereksiz_cols and col != hedef]

# NaN temizle
df_clean = df.dropna(subset=ozellik_cols).reset_index(drop=True)

print(f"Temizleme sonrası: {df_clean.shape}")
print(f"Kaybedilen satır: {len(df) - len(df_clean)}")
print(f"\nSınıf dağılımı (temizlenmiş):")
print(df_clean[hedef].value_counts())
print(f"Pozitif oran: {df_clean[hedef].mean()*100:.1f}%")

# ============================================================
# 9. Özellik Listesi ve Kaydetme
# ============================================================
print("\n" + "=" * 60)
print("9. ÖZELLİK LİSTESİ VE KAYDETME")
print("=" * 60)

print(f"\nToplam özellik sayısı: {len(ozellik_cols)}")
print(f"\nÖzellikler:")
for i, col in enumerate(ozellik_cols, 1):
    dtype = df_clean[col].dtype
    nulls = df_clean[col].isna().sum()
    print(f"  {i:3d}. {col:40s} dtype={str(dtype):10s} nulls={nulls}")

# Kaydet
output_data = {
    'df': df_clean,
    'ozellik_cols': ozellik_cols,
    'hedef': hedef,
    'df_full': df  # tarih bilgisi olan full dataframe
}

output_path = os.path.join(OUTPUT_DIR, 'model_veri_seti.pkl')
with open(output_path, 'wb') as f:
    pickle.dump(output_data, f)
print(f"\nVeri seti kaydedildi: {output_path}")

# Özellik listesini de JSON olarak kaydet
import json
ozellik_bilgi = {
    'hedef': hedef,
    'ozellikler': ozellik_cols,
    'toplam_satir': len(df_clean),
    'pozitif_oran': float(df_clean[hedef].mean()),
}
json_path = os.path.join(OUTPUT_DIR, 'ozellik_listesi.json')
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(ozellik_bilgi, f, ensure_ascii=False, indent=2)
print(f"Özellik listesi kaydedildi: {json_path}")

print("\n" + "=" * 60)
print("ÖZELLİK MÜHENDİSLİĞİ TAMAMLANDI!")
print("=" * 60)
