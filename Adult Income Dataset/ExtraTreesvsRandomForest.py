import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix, roc_curve

# Görselleştirme Teması
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_context("notebook", font_scale=1.0)
palette = sns.color_palette("viridis", n_colors=3)

# ============================================
# 1. VERİ YÜKLEME VE HAZIRLIK (YEREL DOSYA)
# ============================================
columns = [
    "age", "workclass", "fnlwgt", "education", "education_num", 
    "marital_status", "occupation", "relationship", "race", "sex", 
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"
]

# Yerel dosya arama
candidates = [
    Path.cwd() / "adult.data",
    Path.cwd() / "Adult Income Dataset" / "adult.data",
    Path.home() / "Desktop" / "Kod" / "Adult Income Dataset" / "adult.data"
]

data_path = None
for path in candidates:
    if path.exists():
        data_path = path
        print(f"✅ Veri dosyası bulundu: {path}")
        break

if data_path is None:
    print(f"❌ HATA: adult.data dosyası bulunamadı!")
    print(f"   Aranacak yerler: {[str(p) for p in candidates]}")
    exit()

print(f"📂 Yükleniyor: {data_path}")

try:
    # Dosyayı oku (Dikkatli: na_values sütunda boşluk varsa)
    df = pd.read_csv(
        data_path,
        header=None,
        names=columns,
        na_values=["?"],
        skipinitialspace=True,
        engine="python"
    )
    
    # Hedef değişkeni temizle (trailing nokta kaldır)
    df["income"] = df["income"].astype(str).str.strip().str.replace(".", "", regex=False)
    
    # NaN satırlarını sil
    df = df.dropna()
    df = df.reset_index(drop=True)
    
    print(f"✅ Veri yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun")
    print(f"   Sınıf dağılımı: {df['income'].value_counts().to_dict()}")
    
except Exception as e:
    print(f"❌ Dosya okuma hatası: {e}")
    exit()

# Hedef değişken (Binary)
df["income"] = (df["income"] == ">50K").astype(int)

X = df.drop("income", axis=1)
y = df["income"]

# Train/Test Split (Stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✅ Train/Test Split:")
print(f"   Eğitim: {X_train.shape[0]} örnek")
print(f"   Test: {X_test.shape[0]} örnek")
print(f"   Sınıf Oranı: %{y.mean()*100:.1f} (>50K)")

# ============================================
# 2. PIPELINE KURULUMU (SCALING EKLENDI!)
# ============================================
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

print(f"\n📊 Sütun Dağılımı:")
print(f"   Sayısal: {len(num_cols)} ({', '.join(num_cols)})")
print(f"   Kategorik: {len(cat_cols)} ({', '.join(cat_cols)})")

# ✅ SCALING EKLENDİ!
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())  # ← YENI!
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]), cat_cols)
])

# Modeller (class_weight='balanced' - dengesiz sınıflar için)
models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=10, 
        class_weight='balanced', 
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, 
        class_weight='balanced', 
        random_state=42, 
        n_jobs=-1
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300, 
        class_weight='balanced', 
        random_state=42, 
        n_jobs=-1
    )
}

# ============================================
# 3. EĞİTİM VE DETAYLI ANALİZ
# ============================================
results = []
feature_importances = {}
roc_data = {}
conf_matrices = {}

print("\n🚀 Model Eğitimi Başlıyor...\n")

for name, model in models.items():
    start_time = time.time()
    pipe = Pipeline([("pre", preprocessor), ("model", model)])
    
    # Eğitim
    pipe.fit(X_train, y_train)
    elapsed = time.time() - start_time
    
    # Tahminler
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    
    # Metrikler
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    
    results.append({
        "Model": name,
        "Accuracy": acc,
        "AUC": auc,
        "F1-Score": f1,
        "Precision": prec,
        "Recall": rec,
        "Süre (sn)": elapsed
    })
    
    print(f"✅ {name:20s} | Acc: {acc:.4f} | AUC: {auc:.4f} | F1: {f1:.4f} | {elapsed:.2f}s")
    
    # ROC ve Confusion Matrix verileri
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc)
    conf_matrices[name] = confusion_matrix(y_test, y_pred)
    
    # Özellik Önemleri
    try:
        importances = pipe.named_steps["model"].feature_importances_
        
        # OneHot sonrası feature isimleri
        try:
            all_features = list(preprocessor.get_feature_names_out())
        except:
            ohe = pipe.named_steps["pre"].named_transformers_["cat"].named_steps["ohe"]
            ohe_features = list(ohe.get_feature_names_out(cat_cols))
            all_features = num_cols + ohe_features
        
        if len(all_features) == len(importances):
            feat_df = pd.DataFrame({
                "Feature": all_features,
                "Importance": importances
            }).sort_values("Importance", ascending=False)
            
            feature_importances[name] = feat_df.head(10)
    except Exception as e:
        print(f"   (Özellik önem hesaplaması hatası: {type(e).__name__})")

# ============================================
# 4. GELİŞMİŞ GÖRSELLEŞTİRME (DASHBOARD)
# ============================================
results_df = pd.DataFrame(results)

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle(
    "🏆 Yetişkin Gelir Tahmini: Karar Ağacı vs. Topluluk Modelleri",
    fontsize=16,
    fontweight='bold',
    y=0.995
)
plt.subplots_adjust(hspace=0.35, wspace=0.25)

# --- Grafik 1: Performans Metrikleri ---
metrics_cols = ["Accuracy", "AUC", "F1-Score", "Precision", "Recall"]
metrics_data = results_df[["Model"] + metrics_cols].melt(
    id_vars="Model",
    var_name="Metric",
    value_name="Score"
)

sns.barplot(
    data=metrics_data,
    x="Metric",
    y="Score",
    hue="Model",
    ax=axes[0, 0],
    palette=palette,
    hue_order=["Decision Tree", "Random Forest", "Extra Trees"]
)
axes[0, 0].set_ylim(0.6, 1.0)
axes[0, 0].set_title("📊 Performans Metrikleri Karşılaştırması", fontweight="bold", fontsize=12)
axes[0, 0].set_ylabel("Skor")
axes[0, 0].legend(title="Model", loc="lower right")

# --- Grafik 2: ROC Eğrileri ---
colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
for (name, (fpr, tpr, auc)), color in zip(roc_data.items(), colors):
    axes[0, 1].plot(
        fpr, tpr,
        label=f"{name} (AUC = {auc:.4f})",
        linewidth=2.5,
        color=color
    )

axes[0, 1].plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1.5, label="Random")
axes[0, 1].fill_between([0, 1], [0, 1], 1, alpha=0.05, color="gray")
axes[0, 1].set_xlabel("False Positive Rate (FPR)", fontweight="bold")
axes[0, 1].set_ylabel("True Positive Rate (TPR)", fontweight="bold")
axes[0, 1].set_title("📈 ROC Eğrileri (Model Ayrırt Etme Gücü)", fontweight="bold", fontsize=12)
axes[0, 1].legend(loc="lower right", fontsize=10)
axes[0, 1].grid(True, alpha=0.3)

# --- Grafik 3: Özellik Önemleri (Top 8) ---
if feature_importances:
    # Random Forest'ın özellik önemini göster
    rf_imp = feature_importances.get("Random Forest", None)
    if rf_imp is not None:
        top_features = rf_imp.head(8)
        sns.barplot(
            data=top_features,
            y="Feature",
            x="Importance",
            ax=axes[1, 0],
            color="#ff7f0e",
            orient="h"
        )
        axes[1, 0].set_title("⭐ Random Forest - En Önemli 8 Özellik", fontweight="bold", fontsize=12)
        axes[1, 0].set_xlabel("Önem Puanı")

# --- Grafik 4: Confusion Matrix (Random Forest) ---
cm_rf = conf_matrices.get("Random Forest", None)
if cm_rf is not None:
    sns.heatmap(
        cm_rf,
        annot=True,
        fmt='d',
        cmap='Blues',
        ax=axes[1, 1],
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
        xticklabels=["<=50K", ">50K"],
        yticklabels=["<=50K", ">50K"]
    )
    axes[1, 1].set_title("🎯 Karışıklık Matrisi (Random Forest)", fontweight="bold", fontsize=12)
    axes[1, 1].set_xlabel("Tahmin Edilen Sınıf", fontweight="bold")
    axes[1, 1].set_ylabel("Gerçek Sınıf", fontweight="bold")

plt.show()

# ============================================
# 5. DETAYLI SONUÇ TABLOSU
# ============================================
print("\n" + "="*90)
print("📊 DETAYLI SONUÇ TABLOSU")
print("="*90)

results_df_rounded = results_df.copy()
for col in ["Accuracy", "AUC", "F1-Score", "Precision", "Recall"]:
    results_df_rounded[col] = results_df_rounded[col].apply(lambda x: f"{x:.4f}")

print(results_df_rounded.set_index("Model").to_string())

print("\n" + "="*90)
print("🏆 EN İYİ MODEL:")
best_idx = results_df["F1-Score"].idxmax()
best_model_name = results_df.loc[best_idx, "Model"]
print(f"   {best_model_name}")
print("="*90)