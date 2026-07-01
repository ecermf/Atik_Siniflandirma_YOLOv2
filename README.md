# Atik_Siniflandirma_YOLOv2
# Çöp Tespit ve Sınıflandırma Sistemi (YOLOv8)

## 📌 Proje Amacı
Bu proje, atık yönetimini otomatize etmek ve çevre kirliliğini önlemek amacıyla YOLOv8 mimarisi kullanılarak geliştirilmiş bir nesne tespiti (object detection) modelidir. Model, kameralar veya görüntüler üzerinden çeşitli çöp türlerini yüksek doğrulukla tespit edip sınıflandırmaktadır.

## 📊 Veri Seti ve Eğitim Altyapısı
* **Veri Seti:** 9000+ görsel içeren kapsamlı çöp tespit veri seti kullanılmıştır.
* **Donanım:** Google Colab Pro (NVIDIA A100-SXM4-40GB GPU) ortamında eğitilmiştir.
* **Model Mimarisi:** YOLOv8n (Nano)
* **Eğitim Parametreleri:** * Epoch: 200
  * Image Size: 640x640
  * Patience: 20 (Model 200 epoch boyunca aşırı öğrenmeye (overfitting) düşmeden, düzenli bir loss düşüşü sergilemiştir.)

## 🚀 Model Başarımı (Performance Metrics)
200. epoch sonunda elde edilen `best.pt` ağırlık dosyasının doğrulama (validation) sonuçları şöyledir:
* **mAP50:** 0.899 (Sınıflandırma ve tespit doğruluğu)
* **mAP50-95:** 0.690
* **Box Loss (Kutu Kaybı):** ~0.57 (Nesnelerin yerini tespit etmedeki keskinlik)
* **Precision / Recall:** ~0.88 / ~0.84

*Tüm eğitim metrikleri, F1-Confidence eğrileri ve Confusion Matrix (Karmaşıklık Matrisi) detaylarına `runs/train/` klasörü altından ulaşabilirsiniz.*

## 📂 Dosya Yapısı
* `train_notebook.ipynb`: Eğitimin gerçekleştirildiği Google Colab defteri.
* `data.yaml`: Veri seti sınıflarını ve yollarını barındıran yapılandırma dosyası.
* `weights/best.pt`: 200 epoch sonunda elde edilen en optimize model ağırlığı.
* `runs/train/`: Eğitimin kanıtı olan epoch logları (`results.csv`) ve performans grafikleri (`results.png`).

## 💻 Nasıl Çalıştırılır? (Inference)

Gerekli kütüphaneyi kurun:
```bash
pip install ultralytics
