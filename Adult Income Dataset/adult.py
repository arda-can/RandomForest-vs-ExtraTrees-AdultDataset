import os
import sys
import argparse
import re
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import export_text

# --------------------------
# Modeli eğitim verisi ile oluştur veya dosyadan yükle
# --------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "adult_et_pipeline.joblib"

# Sütun isimleri (UCI Adult)
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]

NUM_COLS = [
    "age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"
]

CAT_COLS = [c for c in COLUMNS if c not in NUM_COLS + ["income"]]


# --------------------------
# Argümanlar (erken parse: eğitim/yükleme mantığını etkiler)
# --------------------------

def _parse_max_features(val: Optional[str]):
    """--max-features değerini int/float/str olarak dönüştür.
    Geçerli değerler: int, float (0-1 arası oran), "sqrt", "log2", "none"/None.
    """
    if val is None:
        return None
    v = str(val).strip().lower()
    if v in ("sqrt", "log2"):
        return v
    if v in ("none", "null", ""):
        return None
    # Virgül ile yazılmış ondalıklar için düzeltme
    v2 = v.replace(",", ".")
    try:
        if "." in v2:
            return float(v2)
        return int(v2)
    except ValueError:
        raise ValueError(
            f"Geçersiz --max-features: {val}. int, float (0-1], 'sqrt' veya 'log2' olmalı."
        )


parser = argparse.ArgumentParser(add_help=True)
parser.add_argument("--show-tree", action="store_true", help="Eğitilmiş ExtraTrees içinden bir ağacı yazdır ve opsiyonel PNG kaydet")
parser.add_argument("--tree-index", type=int, default=0, help="Gösterilecek ağaç indeksi (0 tabanlı)")
parser.add_argument("--max-depth", type=int, default=4, help="Metin/PNG çıktısı için maksimum derinlik")
parser.add_argument("--export-png", type=str, default=None, help="PNG çıktısı yolu (örnek: a/adult_tree_0.png)")
parser.add_argument("--font-size", type=int, default=12, help="PNG üzerindeki yazı puntoları (plot_tree fontsize)")
parser.add_argument("--fig-width", type=float, default=22.0, help="PNG için figür genişliği (inç cinsinden)")
parser.add_argument("--fig-height", type=float, default=12.0, help="PNG için figür yüksekliği (inç cinsinden)")
parser.add_argument("--dpi", type=int, default=160, help="PNG çözünürlüğü (dpi)")
parser.add_argument(
    "--max-features",
    type=str,
    default=None,
    help=(
        "K (her düğümde rasgele değerlendirilecek özellik sayısı). int, float (0-1], 'sqrt' veya 'log2'. "
        "Belirtilirse model bu ayarla yeniden eğitilir."
    ),
)
parser.add_argument(
    "--retrain",
    action="store_true",
    help="Mevcut model olsa bile (adult_et_pipeline.joblib) yeniden eğit.",
)

args, unknown = parser.parse_known_args()
_mf = _parse_max_features(args.max_features)


def _find_data_file(auto_download: bool = True) -> Path:
    """adult.data varsa onu, yoksa adult.test dosyasını döndür.

    Arama sırası: script dir, script parent, script parent/a, CWD, CWD/a.
    Eğer bulunamazsa ve auto_download=True ise UCI'den indirmeyi dener.
    """
    candidates = []
    for base in [
        SCRIPT_DIR,
        SCRIPT_DIR.parent,
        SCRIPT_DIR.parent / "a",
        Path.cwd(),
        Path.cwd() / "a",
    ]:
        candidates.append(base / "adult.data")
        candidates.append(base / "adult.test")

    for p in candidates:
        if p.exists():
            return p

    if auto_download:
        try:
            import urllib.request

            url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
            target = SCRIPT_DIR / "adult.data"
            print(f"Veri dosyası bulunamadı; indiriliyor: {url}")
            target.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, target)
            if target.exists():
                print(f"İndirildi: {target}")
                return target
        except Exception as e:
            print(f"İndirme başarısız: {e}")

    raise FileNotFoundError(
        "adult.data veya adult.test bulunamadı ve indirilemedi."
        " Lütfen dosyayı 'a' klasörüne yerleştirin veya internet erişimini etkinleştirin."
    )


def _load_adult_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        header=None,
        names=COLUMNS,
        na_values=["?"],
        skipinitialspace=True,
        comment="|",
        engine="python",
    )
    # adult.test etiketlerinde trailing '.' olabilir
    df["income"] = df["income"].astype(str).str.strip().str.replace(".", "", regex=False)
    # Sadece geçerli etiket satırlarını tut
    df = df[df["income"].isin(["<=50K", ">50K"])].copy()
    return df

# --------------------------
# Modeli yükle veya yeniden eğit
# --------------------------

def _train_and_save(max_features_override=None):
    data_file = _find_data_file()
    df = _load_adult_df(data_file)

    X = df.drop(columns=["income"])  # ham kategorikler
    y = (df["income"].str.strip() == ">50K").astype(int)

    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUM_COLS),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CAT_COLS,
            ),
        ],
        remainder="drop",
    )

    clf_kwargs = dict(n_estimators=300, random_state=42, n_jobs=-1)
    if max_features_override is not None:
        clf_kwargs["max_features"] = max_features_override

    clf = ExtraTreesClassifier(**clf_kwargs)
    _pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
    _pipe.fit(X, y)
    joblib.dump({"pipeline": _pipe, "columns": X.columns.tolist()}, MODEL_PATH)
    return _pipe


pipe = None
if not MODEL_PATH.exists():
    print("Model dosyası bulunamadı. Eğitim verisi ile model oluşturuluyor...")
    if _mf is not None:
        print(f"-> max_features (K) = {_mf}")
    pipe = _train_and_save(max_features_override=_mf)
else:
    if args.retrain or (_mf is not None):
        # İstenen K ile yeniden eğit
        if _mf is not None:
            print(f"Mevcut model bulundu, ancak --max-features verildi. Model yeniden eğitiliyor (K={_mf})…")
        else:
            print("Mevcut model bulundu, yeniden eğitim talep edildi (--retrain).")
        pipe = _train_and_save(max_features_override=_mf)
    else:
        saved = joblib.load(MODEL_PATH)
        pipe = saved["pipeline"]
        saved_cols = saved.get("columns")

# --------------------------
# Komut satırı argümanları (opsiyonel: ağaç görselleştirme)
# --------------------------

def _get_feature_names(pipe: Pipeline):
    pre: ColumnTransformer = pipe["pre"]
    # Tercihen ColumnTransformer.get_feature_names_out kullan
    try:
        names = pre.get_feature_names_out()
        return list(names)
    except Exception:
        pass
    # Geriye dönüş: num kolonları + OHE kolonları birleştir
    num_features = pre.transformers_[0][2]
    cat_transform = pre.named_transformers_["cat"]
    ohe: OneHotEncoder = cat_transform.named_steps["ohe"]
    try:
        cat_features = ohe.get_feature_names_out(pre.transformers_[1][2])
    except Exception:
        # Çok eski sklearn için
        cats = pre.transformers_[1][2]
        cat_features = []
        for base, cats_vals in zip(cats, ohe.categories_):
            cat_features += [f"{base}_{v}" for v in cats_vals]
    return list(num_features) + list(cat_features)


if args.show_tree:
    # Ağaç metin çıktısı
    feature_names = _get_feature_names(pipe)
    est = pipe["clf"].estimators_[max(0, min(args.tree_index, len(pipe["clf"].estimators_) - 1))]
    txt = export_text(est, feature_names=list(feature_names), max_depth=args.max_depth)
    print("\n🌳 ExtraTrees Tek Ağaç (metin)\n")
    print(txt)

    # PNG istenir ise
    if args.export_png:
        try:
            import matplotlib.pyplot as plt
            from sklearn.tree import plot_tree

            plt.figure(figsize=(args.fig_width, args.fig_height), dpi=args.dpi)
            plot_tree(
                est,
                feature_names=feature_names,
                class_names=["<=50K", ">50K"],
                filled=True,
                rounded=True,
                max_depth=args.max_depth,
                impurity=False,
                proportion=True,
                fontsize=args.font_size,
            )
            plt.title(f"Adult Income ExtraTrees — Tree {args.tree_index}", fontsize=max(args.font_size + 2, 10))
            plt.tight_layout()
            out_path = Path(args.export_png)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(out_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.25)
            print(f"\n🖼️ PNG olarak kaydedildi: {out_path.resolve()}")
        except Exception as e:
            print(f"PNG oluşturulurken hata: {e}. Yine de metin ağacı yukarıda yazdırıldı.")
    # Argüman kullanımında etkileşimli girişe geçme
    sys.exit(0)

# --------------------------
# Kullanıcıdan veri al ve tahmin et
# --------------------------

print("\n💼 Extra Trees Gelir Tahmini Modeli (Adult Dataset)\n")

def _norm_text(s: str) -> str:
    # Trim + iç boşlukları sadeleştir
    s = str(s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


# UCI Adult için kanonik kategori listeleri (en sık görülenler)
_CANON = {
    "workclass": [
        "Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov",
        "Local-gov", "State-gov", "Without-pay", "Never-worked",
    ],
    "education": [
        "Bachelors", "Some-college", "11th", "HS-grad", "Prof-school",
        "Assoc-acdm", "Assoc-voc", "9th", "7th-8th", "12th", "Masters",
        "1st-4th", "10th", "Doctorate", "5th-6th", "Preschool",
    ],
    "marital-status": [
        "Married-civ-spouse", "Divorced", "Never-married", "Separated",
        "Widowed", "Married-spouse-absent", "Married-AF-spouse",
    ],
    "occupation": [
        "Tech-support", "Craft-repair", "Other-service", "Sales",
        "Exec-managerial", "Prof-specialty", "Handlers-cleaners",
        "Machine-op-inspct", "Adm-clerical", "Farming-fishing",
        "Transport-moving", "Priv-house-serv", "Protective-serv",
        "Armed-Forces",
    ],
    "relationship": [
        "Wife", "Own-child", "Husband", "Not-in-family",
        "Other-relative", "Unmarried",
    ],
    "race": [
        "White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other",
    ],
    "sex": ["Female", "Male"],
    "native-country": [
        "United-States", "Cambodia", "England", "Puerto-Rico", "Canada", "Germany",
        "Outlying-US(Guam-USVI-etc)", "India", "Japan", "Greece", "South", "China",
        "Cuba", "Iran", "Honduras", "Philippines", "Italy", "Poland", "Jamaica",
        "Vietnam", "Mexico", "Portugal", "Ireland", "France", "Dominican-Republic",
        "Laos", "Ecuador", "Taiwan", "Haiti", "Columbia", "Hungary", "Guatemala",
        "Nicaragua", "Scotland", "Thailand", "Yugoslavia", "El-Salvador",
        "Trinadad&Tobago", "Peru", "Hong", "Holand-Netherlands",
    ],
}

# Yaygın yazım/boşluk/bağlaç hataları için takma ad düzeltmeleri
_ALIASES = {
    "education": {
        "backhelors": "Bachelors",
        "bachelors": "Bachelors",
        "hsgrad": "HS-grad",
        "hs grade": "HS-grad",
        "hs grad": "HS-grad",
        "somecollege": "Some-college",
        "profschool": "Prof-school",
        "assocacdm": "Assoc-acdm",
        "assocvoc": "Assoc-voc",
        "seventh8th": "7th-8th",
        "first4th": "1st-4th",
        "fifth6th": "5th-6th",
    },
    "marital-status": {
        "nevermarried": "Never-married",
        "marriedcivspouse": "Married-civ-spouse",
        "marriedafspouse": "Married-AF-spouse",
        "spouseabsent": "Married-spouse-absent",
    },
    "workclass": {
        "selfempnotinc": "Self-emp-not-inc",
        "selfempinc": "Self-emp-inc",
        "stategov": "State-gov",
        "localgov": "Local-gov",
        "federalgov": "Federal-gov",
        "withoutpay": "Without-pay",
        "neverworked": "Never-worked",
    },
    "occupation": {
        "execmanagerial": "Exec-managerial",
        "profspecialty": "Prof-specialty",
        "otherservice": "Other-service",
        "craftrepair": "Craft-repair",
        "machineopinspct": "Machine-op-inspct",
        "admclerical": "Adm-clerical",
        "farmingfishing": "Farming-fishing",
        "transportmoving": "Transport-moving",
        "privhouseserv": "Priv-house-serv",
        "protectiveserv": "Protective-serv",
    },
    "relationship": {
        "notinfamily": "Not-in-family",
        "ownchild": "Own-child",
        "otherrelative": "Other-relative",
    },
    "race": {
        "asianpacislander": "Asian-Pac-Islander",
        "amerindianeskimo": "Amer-Indian-Eskimo",
    },
    "native-country": {
        "unitedstates": "United-States",
        "puertorico": "Puerto-Rico",
        "dominicanrepublic": "Dominican-Republic",
        "trinidadandtobago": "Trinadad&Tobago",
        "holandnetherlands": "Holand-Netherlands",
        "el-salvador": "El-Salvador",
    },
}


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _normalize_category(col: str, val: str) -> str:
    v = _norm_text(val)
    if not v:
        return v
    key = _norm_key(v)
    # Önce alias düzeltmesi
    alias_for_col = _ALIASES.get(col, {})
    if key in alias_for_col:
        return alias_for_col[key]
    # Kanonik liste içinden normalize eşleşme
    canon = _CANON.get(col)
    if canon:
        norm_map = { _norm_key(c): c for c in canon }
        if key in norm_map:
            return norm_map[key]
    return v


def get_input(prompt, cast_type=str, col: str | None = None):
    val = input(prompt)
    if cast_type is int:
        return int(val)
    if col is not None:
        return _normalize_category(col, val)
    return _norm_text(val)

inputs = {}
inputs["age"] = get_input("Yaşınızı girin: ", int)
inputs["workclass"] = get_input("Çalışma sınıfı (örnek: Private, Self-emp-not-inc, State-gov): ", str, "workclass")
inputs["fnlwgt"] = get_input("Nüfus ağırlığı (fnlwgt): ", int)
inputs["education"] = get_input("Eğitim durumu (örnek: Bachelors, HS-grad, Some-college): ", str, "education")
inputs["education-num"] = get_input("Eğitim yılı sayısı: ", int)
inputs["marital-status"] = get_input("Medeni durumu (örnek: Never-married, Married-civ-spouse): ", str, "marital-status")
inputs["occupation"] = get_input("Meslek (örnek: Exec-managerial, Prof-specialty): ", str, "occupation")
inputs["relationship"] = get_input("Aile içi konumu (örnek: Husband, Not-in-family): ", str, "relationship")
inputs["race"] = get_input("Irk (örnek: White, Black, Asian-Pac-Islander): ", str, "race")
inputs["sex"] = get_input("Cinsiyet (Male, Female): ", str, "sex")
inputs["capital-gain"] = get_input("Sermaye kazancı: ", int)
inputs["capital-loss"] = get_input("Sermaye kaybı: ", int)
inputs["hours-per-week"] = get_input("Haftalık çalışma saati: ", int)
inputs["native-country"] = get_input("Ülke (örnek: United-States, Mexico): ", str, "native-country")

# DataFrame satırı oluştur (kolon sırası eğitimin X kolonlarıyla aynı)
user_df = pd.DataFrame([{k: inputs.get(k, None) for k in (pipe["pre"].transformers_[0][2] + pipe["pre"].transformers_[1][2])}])

# Tahmin et
pred = pipe.predict(user_df)[0]
label = ">50K" if pred == 1 else "<=50K"

# Olasılık (varsa)
prob = None
try:
    prob = pipe.predict_proba(user_df)[0, 1]
except Exception:
    pass

print(f"\n📌 Tahmin edilen gelir sınıfı: {label}")
if prob is not None:
    print(f"🔎 '>50K' olasılığı: {prob:.3f}")
# Örnek komut satırı girişi için PowerShell:


#$lines = @('40','Private','220','Bachelors','50','Married-civ-spouse','Prof-specialty','Husband','White','Male','400','0','55','United-States')
#>> $input_str = $lines -join "`n"
#>> $input_str | python "C:\Users\ardac\Desktop\Kod\Adult Income Dataset\adult.py"