# 📊 Adult Income Prediction & Tree Ensemble Comparison

Bu proje, **Adult Income (Census Income)** veri setini kullanarak bireylerin yıllık gelirinin **50.000$** üzerinde olup olmadığını tahmin eden makine öğrenmesi modelleri geliştirir.

Proje, özellikle **Extra Trees** ve **Random Forest** algoritmalarının performansını karşılaştırmaya ve gelir tahmini olasılıklarını detaylı analiz etmeye odaklanmıştır.

## 📂 Proje İçeriği ve Dosyalar

Bu depo, analiz ve modelleme süreçlerini içeren 3 temel dosyadan oluşur:

### 1. `Adult_Income_ExtraTrees.ipynb` (Ana Analiz ve Olasılıklar)
* **Amaç:** Veri setinin detaylı analizi ve Extra Trees modeli ile ana tahminleme.
* **İçerik:**
    * Veri yükleme ve ön işleme (Eksik verilerin doldurulması, One-Hot Encoding).
    * **Olasılık Analizi:** Bireylerin gelirinin 50K'yı geçme ihtimalini (`predict_proba`) hesaplar.
    * **Metrikler:** Brier Score, ROC AUC, PR AUC gibi hassas metriklerle modelin güvenilirliğini ölçer.
    * Görselleştirme: Karışıklık matrisi (Confusion Matrix) ve başarı grafikleri.

### 2. `ExtraTreesvsRandomForest.py` (Model Kıyaslama)
* **Amaç:** İki güçlü topluluk (ensemble) algoritmasını kafa kafaya kıyaslamak.
* **İçerik:**
    * **Extra Trees Classifier** vs **Random Forest Classifier**.
    * Aynı veri seti üzerinde eğitim süreleri, doğruluk oranları ve F1 skorlarının karşılaştırılması.
    * Hangi modelin bu veri seti için daha verimli olduğunun raporlanması.

### 3. `adult.py` (Yardımcı Araçlar)
* **Amaç:** Projenin omurgasını oluşturan yardımcı fonksiyonlar.
* **İçerik:**
    * Sütun isimlerinin tanımlanması (`COLUMNS`, `NUM_COLS`, `CAT_COLS`).
    * Veri setinin yüklenmesi ve pipeline (boru hattı) mimarisinin kurulması.
    * Tekrar kullanılabilir kod bloklarını içerir.

---

## 🚀 Kurulum

Projeyi kendi bilgisayarınızda çalıştırmak için gerekli kütüphaneleri yükleyin:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib