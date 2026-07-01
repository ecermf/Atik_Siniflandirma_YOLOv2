import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

# Başlık ve versiyon güncellendi
st.set_page_config(page_title="AI Akıllı Atık Yönetim Sistemi v2.0", layout="wide")
st.title("🗑️ Yapay Zeka Destekli Atık Sınıflandırma Dashboard'u")
st.write("Dönem Projesi - Final Sürümü (Geliştirilmiş Arayüz & Metrikler)")

@st.cache_resource
def load_model():
    return YOLO('models/best.pt')

try:
    model = load_model()
except Exception as e:
    st.error(f"Model yüklenirken hata oluştu! 'models/best.pt' dosyasını kontrol edin. Hata: {e}")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("1. Görüntü Yükleme")
    uploaded_file = st.file_uploader("Bir atık fotoğrafı seçiniz...", type=["jpg", "jpeg", "png"])
    
    st.header("2. Analiz Sonucu")
    result_textbox = st.empty()
    result_textbox.text_input("Tespit Edilen Atık Türü:", value="Görüntü bekleniyor...", disabled=True, key="init_box")
    
    # Yeni eklenen analitik panel alanı
    st.subheader("📊 Tespit Detayları ve Güven Skoru")
    details_placeholder = st.empty()
    details_placeholder.info("Model tahmini ve metrikler bekleniyor...")

with col2:
    st.header("3. Nesne Tespiti Görseli")
    image_placeholder = st.empty()

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)
    
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    results = model.predict(source=img_bgr, conf=0.25)
    
    res_plotted = results[0].plot()
    res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
    
    image_placeholder.image(res_rgb, use_container_width=True)
    
    # Nesneleri, etiketleri ve güven oranlarını topluyoruz
    detected_items = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        conf = float(box.conf[0]) * 100  # Güven oranını yüzdeye çevirme
        detected_items.append((cls_name, conf))
    
    if detected_items:
        unique_classes = list(set([item[0] for item in detected_items]))
        result_text = ", ".join(unique_classes).upper()
        
        result_textbox.text_input("Tespit Edilen Atık Türü:", value=result_text, disabled=True, key="updated_box")
        
        # Dinamik olarak nesne sayısı ve güven oranlarını ekrana yazdırma
        details_md = f"**Tespit Edilen Toplam Nesne Sayısı:** {len(detected_items)}\n\n"
        for name, conf in detected_items:
            details_md += f"- **Sınıf:** {name.upper()} | **Yapay Zeka Güven Oranı:** %{conf:.2f}\n"
        
        details_placeholder.success(details_md)
    else:
        result_textbox.text_input("Tespit Edilen Atık Türü:", value="NESNE ALGILANAMADI", disabled=True, key="failed_box")
        details_placeholder.warning("Sistem bu görüntüde net bir çöp sınıfı ayrıştıramadı.")
