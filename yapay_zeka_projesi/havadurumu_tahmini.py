import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 1. Kayıtlı modeli yükle
model = joblib.load('hava_durumu_modeli.pkl')
print("Kayıtlı hava durumu modeli başarıyla yüklendi!")

# 2. Veriyi oku ve hazırla
df = pd.read_excel('Birlesik_Meteoroloji_Verisi_2022_2025.xlsx')
df['Sicaklik_Dun'] = df['Sıcaklık_C'].shift(1)
df['Nem_Dun'] = df['Nem_Yuzde'].shift(1)
df['Ruzgar_Dun'] = df['Ruzgar_Hizi_ms'].shift(1)
df = df.dropna().reset_index(drop=True)

X = df[[
    'Ay', 'Gün', 
    'Nem_Yuzde', 'Ruzgar_Hizi_ms', 'Gunes_Radyasyonu',
    'Sicaklik_Dun', 'Nem_Dun', 'Ruzgar_Dun'
]]
y = df['Sıcaklık_C']

_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 3. Tahmin yap
y_pred = model.predict(X_test)
print("Test verileri için tahminler hesaplandı ve çoklu grafik hazırlanıyor...")

# 4. Çoklu Parametre Grafiği (Alt alta 3 grafik)
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

# Sıcaklık
axes[0].plot(y_test.values[:100], label='Gerçek Sıcaklık', color='blue')
axes[0].plot(y_pred[:100], label='Kayıtlı Model Tahmini', color='red', linestyle='--')
axes[0].set_title('Kayıtlı Model - Çoklu Meteorolojik Parametre Analizi (İlk 100 Gün)')
axes[0].set_ylabel('Sıcaklık (°C)')
axes[0].legend(loc='upper left')
axes[0].grid(True)

# Nem
nem_test = df['Nem_Yuzde'].iloc[len(df) - len(X_test):]
axes[1].plot(nem_test.values[:100], label='Nem Yüzdesi (%)', color='green')
axes[1].set_ylabel('Nem (%)')
axes[1].legend(loc='upper left')
axes[1].grid(True)

# Rüzgar Hızı
ruzgar_test = df['Ruzgar_Hizi_ms'].iloc[len(df) - len(X_test):]
axes[2].plot(ruzgar_test.values[:100], label='Rüzgar Hızı (m/s)', color='orange')
axes[2].set_ylabel('Rüzgar (m/s)')
axes[2].set_xlabel('Günler')
axes[2].legend(loc='upper left')
axes[2].grid(True)

plt.tight_layout()
plt.show()