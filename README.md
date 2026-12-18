# ♻️ Akıllı Atık Sınıflandırma Sistemi

Derin öğrenme ve görüntü işleme ile atıkları (karton, cam, metal, kağıt, plastik, çöp) **kamera görüntüsünden gerçek zamanlı** sınıflandıran bir sistem.

## 🚀 Özellikler

- **Model:** MobileNetV2 (ImageNet ağırlıklarıyla transfer learning)
- **Veri:** Kaggle [Garbage Classification](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification) veri seti, 6 sınıf
- **Eğitim ortamı:** Google Colab (GPU)
- **Arayüz:** OpenCV ile webcam üzerinden canlı tahmin
- **Doğrulama başarısı:** %76.54

## 📁 Dosyalar

| Dosya | Açıklama |
|---|---|
| `model.ipynb` | Veri setini indirme, modeli eğitme ve kaydetme |
| `app.py` | Eğitilmiş modelle webcam üzerinden gerçek zamanlı sınıflandırma |
| `atik_siniflandirma_modeli.h5` | Eğitilmiş model ağırlıkları |
| `Derin Öğrenme Modeli ile Gerçek Zamanlı Atık Sınıf.docx` | Proje raporu |

## 🛠️ Kurulum

```bash
git clone https://github.com/meteklc/Atik_Ayristirma.git
cd Atik_Ayristirma
pip install -r requirements.txt
python app.py
```

Kamera açılır, tahmin edilen sınıf ve güven oranı ekranda görünür. Kapatmak için `q` tuşuna basın.

## 📊 Eğitim Sonuçları

<img width="902" height="670" alt="Doğruluk grafiği" src="https://github.com/user-attachments/assets/50c2dc76-61a8-4070-a1b3-ea97c6a91859" />
<img width="902" height="681" alt="Kayıp grafiği" src="https://github.com/user-attachments/assets/4a4f5724-a6f3-4aee-a14f-aaf18a141c33" />

## 🔮 Geliştirilebilecekler

- Veri artırma (augmentation) ve fine-tuning ile doğruluğu yükseltmek
- Sınıf dengesizliğini gidermek
- Modeli TensorFlow Lite'a çevirip mobil/gömülü cihazda çalıştırmak
