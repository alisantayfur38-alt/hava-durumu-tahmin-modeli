import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib
import json

# 1. Veriyi okuyalım
df = pd.read_excel('Birlesik_Meteoroloji_Verisi_2022_2025.xlsx')

# 2. Akıllı Özellikler (Lag / Geçmiş Gün Hafızası) Ekleme
df['Sicaklik_Dun'] = df['Sıcaklık_C'].shift(1)
df['Nem_Dun'] = df['Nem_Yuzde'].shift(1)
df['Ruzgar_Dun'] = df['Ruzgar_Hizi_ms'].shift(1)

# Boş satırı temizleyelim
df = df.dropna().reset_index(drop=True)

# 3. Girdiler (X) ve Hedef (y) Seçimi
X = df[[
    'Ay', 'Gün', 
    'Nem_Yuzde', 'Ruzgar_Hizi_ms', 'Gunes_Radyasyonu',
    'Sicaklik_Dun', 'Nem_Dun', 'Ruzgar_Dun'
]]

hedef_sutun = 'Sıcaklık_C'
y = df[hedef_sutun]

# 4. Eğitim ve Test Olarak Bölme
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

print(f"Eğitim Verisi: {len(X_train)} gün | Test Verisi: {len(X_test)} gün")

# 4.1. KRİTİK ADIM: KNN mesafe temelli olduğu için verileri ölçeklendiriyoruz
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Model Eğitimi (KNN)
model = KNeighborsRegressor(n_neighbors=5, metric='minkowski')
model.fit(X_train_scaled, y_train)
print("KNN Modeli başarıyla eğitildi!")

# 6. EĞİTİLEN MODELİ VE SCALER'I DİSKE KAYDETME
model_dosya_adi = 'hava_durumu_knn_model.pkl'
joblib.dump(model, model_dosya_adi)
joblib.dump(scaler, 'scaler.pkl')
print(f"Model başarıyla '{model_dosya_adi}' adıyla ve scaler kaydedildi!")

# 7. Test ve Başarı Ölçümü
y_pred = model.predict(X_test_scaled)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"\n--- KNN MODEL SONUÇLARI ---")
print(f"Model Başarı Skoru (R² Score): {r2:.4f}")
print(f"Hata Payı (RMSE): {rmse:.4f}")

# 8. C# Arayüzü İçin JSON Çıktısı Oluşturma
son_tahmin_sicaklik = float(y_pred[-1])
durum_metni = "Güneşli" if son_tahmin_sicaklik > 20 else "Serin / Bulutlu"

tahmin_sonucu = {
    "durum": durum_metni,
    "sicaklik": round(son_tahmin_sicaklik, 2)
}

with open("tahmin.json", "w", encoding="utf-8") as dosya:
    json.dump(tahmin_sonucu, dosya, ensure_ascii=False, indent=4)

print("✅ YZ tahmini başarıyla 'tahmin.json' dosyasına kaydedildi!")

# 9. ÇOKLU PARAMETRE GÖRSELLEŞTİRME (Grafikleri Ekrana Getirme)
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

# 1. Grafik: Sıcaklık Karşılaştırması
axes[0].plot(y_test.values[:100], label='Gerçek Sıcaklık', color='blue')
axes[0].plot(y_pred[:100], label='KNN Model Tahmini', color='red', linestyle='--')
axes[0].set_title('KNN (K-Nearest Neighbors) Hava Durumu Tahmin Analizi (İlk 100 Gün)')
axes[0].set_ylabel('Sıcaklık (°C)')
axes[0].legend(loc='upper left')
axes[0].grid(True)

# 2. Grafik: Nem Yüzdesi
nem_test = df['Nem_Yuzde'].iloc[len(X_train):]
axes[1].plot(nem_test.values[:100], label='Nem Yüzdesi (%)', color='green')
axes[1].set_ylabel('Nem (%)')
axes[1].legend(loc='upper left')
axes[1].grid(True)

# 3. Grafik: Rüzgar Hızı
ruzgar_test = df['Ruzgar_Hizi_ms'].iloc[len(X_train):]
axes[2].plot(ruzgar_test.values[:100], label='Rüzgar Hızı (m/s)', color='orange')
axes[2].set_ylabel('Rüzgar (m/s)')
axes[2].set_xlabel('Günler')
axes[2].legend(loc='upper left')
axes[2].grid(True)

plt.tight_layout()
plt.show()