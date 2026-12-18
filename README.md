# Banka Müşteri Churn Tahmini

Banka müşterilerinin bankadan ayrılma eğilimini (churn) tahmin etmeye yönelik bir makine öğrenmesi projesidir. Random Forest, Gradient Boosting ve LightGBM modelleri karşılaştırılmış; veri setindeki sınıf dengesizliği SMOTE yöntemiyle giderilmiştir.

---

## İçindekiler

- [Veri Seti](#veri-seti)
- [Yöntem](#yöntem)
- [Sonuçlar](#sonuçlar)
- [Kurulum](#kurulum)
- [Proje Yapısı](#proje-yapısı)
- [Kaynakça](#kaynakça)

---

## Veri Seti

Kaynak: [Kaggle — Churn Prediction for Credit Card Customer](https://www.kaggle.com/datasets/mukeshmanral/churn-prediction-for-credit-card-customer/data)

Veri seti 10.000 banka müşterisine ait demografik ve finansal bilgilerden oluşmaktadır. Hedef değişken `Exited` olup sınıf dağılımı %80 (kaldı) / %20 (ayrıldı) şeklinde dengesizdir.

| Değişken | Açıklama |
|---|---|
| `CreditScore` | Kredi puanı (350–850) |
| `Geography` | Ülke (France, Germany, Spain) |
| `Gender` | Cinsiyet |
| `Age` | Yaş |
| `Tenure` | Bankadaki yıl sayısı |
| `Balance` | Hesap bakiyesi |
| `NumOfProducts` | Sahip olunan ürün sayısı |
| `HasCrCard` | Kredi kartı varlığı |
| `IsActiveMember` | Aktif üyelik durumu |
| `EstimatedSalary` | Tahmini maaş |
| `Exited` | Bankadan ayrılma (hedef değişken) |

---

## Yöntem

### Keşifsel Veri Analizi

Histogram, boxplot ve korelasyon matrisi ile değişkenler incelenmiştir. Öne çıkan bulgular:

- Alman müşterilerin terk oranı %32 ile Fransa (%16) ve İspanya'ya (%17) kıyasla belirgin biçimde yüksektir.
- 3 veya 4 ürüne sahip müşterilerin neredeyse tamamı churn olmuştur (%82–%100).
- Hesap bakiyesi sıfır olan müşteriler görece daha az terk etmiştir.
- Kredi skoru 405'in altında olan 21 müşterinin tamamı churn olmuştur.

### Türetilmiş Değişkenler

| Değişken | Açıklama |
|---|---|
| `credit_score_table` | Kredi skoru, uluslararası derecelendirme tablosuna göre gruplandırıldı |
| `Age` (gruplandırılmış) | 18–30=1, 30–40=2, 40–50=3, 50–60=4, 60–92=5 |
| `retired` | Ülkeye göre emeklilik yaşı bazlı ikili değişken |
| `NOP*` | NumOfProducts'ın churn riskine göre yeniden sıralanmış hali |
| `Balance0` | Hesap bakiyesinin sıfır olup olmadığını gösteren ikili değişken |
| `smallerthan405` | Kredi skoru 405 altında mı |
| `Tenure/NumOfProducts` | Ürün başına bankada geçirilen süre |
| `ES/Age`, `ES/Tenure`, `ES/Score` | Tahmini maaş bazlı oran değişkenleri |
| `Balance/ES` | Bakiye/maaş oranı |

### Ön İşleme

`Geography` ve `Gender` değişkenlerine one-hot encoding uygulanmıştır. Sayısal değişkenler aykırı değerlere karşı dayanıklı olması nedeniyle Robust Scaler ile ölçeklenmiştir. Sınıf dengesizliği SMOTE ile giderilmiştir.

### Modeller

Random Forest, Gradient Boosting ve LightGBM modelleri 10 katlı çapraz doğrulama ile değerlendirilmiştir. LightGBM için hiperparametre arama da yapılmış ancak varsayılan değerlerin üzerine çıkılamamıştır.

---

## Sonuçlar

| Model | CV Doğruluk | Test Doğruluk | Churn Recall (Test) |
|---|---|---|---|
| Random Forest | %85.3 | %84.6 | %42 |
| Gradient Boosting | %86.3 | %85.3 | %43 |
| LightGBM | %85.8 | **%85.8** | %47 |
| Random Forest + SMOTE | %90.2* | %82.0 | %54 |
| **LightGBM + SMOTE** | %89.2* | %84.7 | **%55** |

\* SMOTE uygulanmış eğitim verisi üzerinde hesaplandığı için iyimserdir; gerçek performans için test sütunu esas alınmalıdır.

**LightGBM + SMOTE**, ayrılan müşterileri en yüksek oranda yakaladığı için tercih edilmiştir. Test doğruluğu, SMOTE'suz LightGBM'e göre yaklaşık 1 puan düşükken churn recall %47'den %55'e çıkmaktadır.

En belirleyici değişkenler `Age`, `NumOfProducts`, `EstimatedSalary`, `Tenure/Age`, `ES/Tenure` ve `Geography_Germany` olarak öne çıkmıştır.

---

## Kurulum

```bash
pip install -r requirements.txt
```

Veri setini Kaggle'dan indirip `data/Churn.csv` olarak kaydedin, ardından notebook'ları sırayla çalıştırın:

```bash
jupyter notebook
```

---

## Proje Yapısı

```
churn-prediction/
├── README.md
├── requirements.txt
├── data/
│   └── Churn.csv
└── notebooks/
    ├── 1_eda.ipynb
    ├── 2_preprocessing.ipynb
    └── 3_modeling.ipynb
```

---

## Kaynakça

1. [Kaggle — Churn Prediction for Credit Card Customer](https://www.kaggle.com/datasets/mukeshmanral/churn-prediction-for-credit-card-customer/data)
2. [SMOTE for Imbalanced Classification with Python](https://www.analyticsvidhya.com/blog/2020/10/overcoming-class-imbalance-using-smote-techniques/)
3. [LightGBM — Veri Bilimi Okulu](https://www.veribilimiokulu.com/lightgbm/)
4. [Veri Görselleştirme Kataloğu](https://datavizcatalogue.com/TR/arama.html)
5. [How to Build a Customer Churn Prediction Model in Python?](https://365datascience.com/tutorials/python-tutorials/how-to-build-a-customer-churn-prediction-model-in-python/)
6. [Python — Customer Churn Analysis Prediction](https://www.geeksforgeeks.org/python-customer-churn-analysis-prediction/)
