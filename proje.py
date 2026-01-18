import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# 1. Veriyi Yükle
data = pd.read_csv("insurance.csv")


data_encoded = pd.get_dummies(data, columns=['sex', 'smoker', 'region'], drop_first=True)

X = data_encoded.drop('charges', axis=1)
y = data_encoded['charges']

print("Veri hazırlandı! İşte makinenin göreceği ilk 5 satır:")
print(X.head())


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()

model.fit(X_train, y_train)

print("Tebrikler! Model başarıyla eğitildi. Artık sigorta uzmanı oldu.")


from sklearn.metrics import r2_score


y_pred = model.predict(X_test)


karsilastirma = pd.DataFrame({"Gerçek": y_test.values, "Tahmin": y_pred})
print("\n--- İlk 5 Tahmin Karşılaştırması ---")
print(karsilastirma.head())


puan = r2_score(y_test, y_pred)
print(f"\nModelin Başarı Puanı (R2 Score): {puan:.2f}")



etkiler = pd.DataFrame({
    "Ozellik": X.columns,
    "Etki_Gucu": model.coef_
})

# Büyükten küçüğe sıralayalım ki en önemliyi görelim
etkiler = etkiler.sort_values(by='Etki_Gucu', ascending=False)

print("\n--- Fiyatı En Çok Artıran/Azaltan Sebepler ---")
print(etkiler)

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 6))
sns.barplot(x="Etki_Gucu", y="Ozellik", data=etkiler, palette="viridis")
plt.title("Sigorta Masrafını En Çok Ne Etkiliyor?")
plt.xlabel("Fiyata Etkisi (Dolar/TL)")
plt.show() 


# --- FİNAL: KULLANICI İLE KONUŞMA KISMI ---
print("\n" + "*"*30)
print("SİGORTA YAPAY ZEKASI HAZIR")
print("*"*30)

def tahmini_hesapla():
    print("\nLütfen bilgilerinizi girin:")
    
    # Kullanıcıdan verileri alıyoruz
    yas = float(input("Yaşınız kaç?: "))
    bmi = float(input("Vücut Kitle İndeksiniz (BMI) kaç? (Örn: 25.0): "))
    cocuk = int(input("Kaç çocuğunuz var?: "))
    
    sigara = input("Sigara içiyor musunuz? (evet/hayır): ").lower()
    cinsiyet = input("Cinsiyetiniz? (erkek/kadın): ").lower()
    

    yeni_veri = pd.DataFrame(columns=X.columns)
    yeni_veri.loc[0] = 0 # Önce hepsini sıfırla
    
    yeni_veri['age'] = yas
    yeni_veri['bmi'] = bmi
    yeni_veri['children'] = cocuk
    
    if sigara == 'evet':
        yeni_veri['smoker_yes'] = 1
    
    if cinsiyet == 'erkek':
        yeni_veri['sex_male'] = 1
        
    sonuc = model.predict(yeni_veri)
    print(f"\n>>> Yapay Zekanın Tahmini: {sonuc[0]:.2f} Dolar")

tahmini_hesapla()


