# NeuroConnectAI

**NeuroConnectAI**, **ABIDE I** (*Autism Brain Imaging Data Exchange*) veri seti üzerinde **C-PAC** ön işleme hattıyla çıkarılmış **CC200** ROI zaman serilerini kullanarak dinlenme durumu fMRI (rs-fMRI) fonksiyonel bağlantı sınıflandırması ve açıklanabilirlik analizi yapan, tekrarlanabilir bir araştırma hattıdır.

> **Ders Projesi:** Bu proje **BSM-440 Yapay Sinir Ağları** dersi kapsamında yapılmıştır.
>
> **Sorumluluk Reddi:** Yalnızca araştırma amaçlıdır. Üretilen skorlar kalibre edilmemiş araştırma skorlarıdır ve açıklanabilirlik çıktıları nedensel veya klinik tanı kanıtı niteliği taşımaz.

---

## Genel Bakış

NeuroConnectAI, 200 bölgeli Craddock parselasyonundan (`rois_cc200`) elde edilen fonksiyonel bağlantı matrisleriyle Otizm Spektrum Bozukluğu (ASD) ve Tipik Gelişen Kontrol (TDC) gruplarını ayırt etmede klasik makine öğrenmesi ve derin öğrenme modellerini karşılaştırır:

- **Ön İşleme ve Kalite Kontrol (QC):** `nilearn` üzerinden kalite kontrolünden geçmiş ABIDE I (`cpac`, bant-geçiş filtreli, global sinyal regresyonsuz) zaman serilerini indirir; geçersiz etiket, kimlik veya sinyal içeren örnekleri eler; simetrik Fisher-z bağlantı matrisleri ($200 \times 200$, üst üçgende $19{,}900$ benzersiz bağlantı) üretir ve katmanlı (stratified) %70 / %15 / %15 eğitim / doğrulama / test ayrımı oluşturur (20 merkezden 856 kabul edilen, 15 elenen katılımcı).
- **Model Karşılaştırmaları:** `Dummy`, RBF `SVM`, `MLP`, `MLP_no_dropout` (ablasyon), `PCA_MLP` (128 PCA bileşeni) ve doğrudan $200 \times 200$ matris üzerinde çalışan 2B `CNN` modellerini eğitip karşılaştırır.
- **İstatistiksel Değerlendirme:** Test seti üzerinde bootstrap %95 ROC-AUC güven aralıkları, tek yönlü Mann-Whitney U $p$-değerleri ($H_1: \text{AUC} > 0.5$), ROC eğrileri, karmaşıklık (confusion) matrisleri ve eğitim/doğrulama kayıp grafiklerini üretir.
- **Merkezler Arası Genelleme (LOSO):** Uygun 18 ABIDE veri toplama merkezinin tamamında (seçici örnekleme olmadan) *Leave-One-Site-Out* (LOSO) SVM genelleme testi uygular.
- **Açıklanabilirlik ve Arayüz:** Eğitim seti grup fark haritası, doğrulama seti MLP `gradient × input` bağlantı önem sıralaması, dairesel konnektogram, isteğe bağlı 3B etkileşimli beyin görünümü ve **Streamlit** araştırma panosu sunar.

---

## Karşılaştırma Sonuçları (ABIDE I, C-PAC CC200)

Önceden hesaplanmış test seti metrikleri (`analysis/analysis.csv`, kabul edilen katılımcı sayısı $N = 856$):

| Model | ROC-AUC | %95 Güven Aralığı | Macro-F1 | Doğruluk (Accuracy) | Duyarlılık (Sensitivity) | Özgüllük (Specificity) | $p$ ($\text{AUC} > 0.5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP** | **0.753** | [0.666, 0.834] | **0.705** | **0.705** | **0.717** | 0.696 | $3.97 \times 10^{-7}$ |
| **SVM** | 0.710 | [0.616, 0.799] | 0.669 | 0.674 | 0.583 | 0.754 | $2.06 \times 10^{-5}$ |
| **PCA_MLP** | 0.693 | [0.601, 0.782] | 0.661 | 0.667 | 0.583 | 0.739 | $8.30 \times 10^{-5}$ |
| **MLP_no_dropout** | 0.648 | [0.550, 0.740] | 0.581 | 0.597 | 0.433 | 0.739 | $1.97 \times 10^{-3}$ |
| **CNN** | 0.523 | [0.420, 0.623] | 0.348 | 0.535 | 0.000 | 1.000 | $0.324$ |
| **Dummy** | 0.500 | [0.500, 0.500] | 0.348 | 0.535 | 0.000 | 1.000 | $1.000$ |

Uygun 18 merkezde Leave-One-Site-Out (LOSO) SVM genelleme sonucu (`analysis/site_holdout_svm.csv`): ortalama AUC **0.719** (OHSU merkezinde `0.487` ile LEUVEN_2 merkezinde `0.859` arasında; NYU merkezinde $n = 170$ ile `0.810`).

---

## Gereksinimler ve Kurulum

Proje, doğrulanan **Python 3.11.9** sürümüne ve aşağıdaki kütüphane sürümlerine sabitlenmiştir (`tensorflow==2.21.0`, `scikit-learn==1.9.1`, `nilearn==0.14.1`, `numpy==2.4.6`, `pandas==3.1.1`, `scipy==1.17.1`, `matplotlib==3.11.2`, `joblib==1.6.0`, `streamlit==1.67.0`).

### Seçenek 1: `uv` ile Kurulum (Önerilen)

`uv`, `.python-version` dosyasına göre Python 3.11.9'u otomatik indirir ve `uv.lock` üzerinden birebir aynı sanal ortamı kurar:

```bash
uv sync
```

Komutları doğrudan `uv run` ile çalıştırabilirsiniz:

```bash
uv run streamlit run app.py
uv run neuroconnect --help
```

### Seçenek 2: `pip` ve `requirements.txt` ile Kurulum

Sisteminizde **Python 3.11** (önerilen `3.11.9`) yüklü olduğundan emin olun:

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Kurulum sonrası komutları `python -m neuroconnect` veya `streamlit` üzerinden çalıştırabilirsiniz:

```bash
streamlit run app.py
python -m neuroconnect --help
```

---

## Kullanım

### Araştırma Panosunu (Dashboard) Başlatma

`analysis/` ve `visualizations/` klasörlerindeki önceden hesaplanmış tablo ve grafikler repoda bulunduğu için bağımlılıkları kurduktan hemen sonra arayüzü açabilirsiniz:

```bash
# uv ile
uv run streamlit run app.py

# Aktif sanal ortam (venv) ile
streamlit run app.py
```

### Veri ve Eğitim Hattını Uçtan Uca Çalıştırma

Tüm aşamalar tek bir komut satırı arayüzü (`uv run neuroconnect <komut>` veya `python -m neuroconnect <komut>`) üzerinden yönetilir:

```bash
# 1. ABIDE I C-PAC CC200 verisini indir (isteğe bağlı; `prepare` de otomatik indirir)
uv run neuroconnect download

# 2. Kalite kontrol, Fisher-z matrisleri ve katmanlı %70/%15/%15 ayrımı -> data/processed/
uv run neuroconnect prepare

# 3. Dummy, SVM, MLP, MLP_no_dropout, PCA_MLP ve CNN eğitimi -> data/results/ & saved_models/
uv run neuroconnect train

# 4. İstatistiksel analiz (bootstrap CI, p-değerleri, ROC, karmaşıklık ve kayıp grafikleri) -> analysis/
uv run neuroconnect evaluate

# 5. Leave-One-Site-Out (LOSO) SVM merkez genelleme testi -> analysis/site_holdout_svm.csv
uv run neuroconnect site-test

# 6. Grup fark haritası, MLP gradient × input açıklanabilirliği ve konnektogram -> visualizations/
uv run neuroconnect visualize

# Veya 2–6. aşamaların tamamını sırayla çalıştırın:
uv run neuroconnect run-all
```

> **İsteğe Bağlı 3B Anatomik Konnektom:** Bağımsız olarak doğrulanmış CC200 MNI koordinatlarını (`roi,x,y,z` sütunları ve `1..200` sıralı `roi` değerleriyle) `data/cc200_coordinates.csv` konumuna koyarsanız, `neuroconnect visualize` etkileşimli 3B beyin çıktısını `visualizations/brain.html` olarak da üretir.

### Birim Testlerini Çalıştırma

```bash
uv run python -m unittest discover -s tests -v
```

---

## Proje Yapısı

```text
NeuroConnectAI/
├── pyproject.toml           # Proje tanımı, sabitlenmiş bağımlılıklar ve CLI giriş noktası
├── uv.lock                  # uv için tekrarlanabilir kilit dosyası
├── requirements.txt         # pip install -r requirements.txt için sabitlenmiş bağımlılıklar
├── .python-version          # Sabitlenmiş Python 3.11.9 sürüm bilgisi
├── app.py                   # Streamlit araştırma panosu
├── neuroconnect/
│   ├── __init__.py
│   ├── __main__.py          # `python -m neuroconnect` çağrısını destekler
│   ├── cli.py               # Tüm aşamalar için birleşik CLI
│   ├── config.py            # Ortak dosya yolları ve sabitler
│   ├── features.py          # ROI kalite kontrolü ve Fisher-z üst üçgen öznitelik çıkarımı
│   ├── download.py          # ABIDE I C-PAC CC200 veri indirici (Nilearn)
│   ├── prepare.py           # QC filtreleme, Fisher-z dönüşümü, katmanlı veri ayrımı
│   ├── train.py             # Klasik ve Keras model eğitimi
│   ├── evaluate.py          # Bootstrap AUC CI, Mann-Whitney U p-değerleri, ROC/CM/kayıp grafikleri
│   ├── site_test.py         # Leave-One-Site-Out (LOSO) SVM merkez testi
│   └── visualize.py         # Grup farkı, gradient × input önem grafiği ve konnektogram
├── tests/
│   └── test_features.py     # Öznitelik çıkarımı ve CLI birim testleri
├── analysis/                # Önceden hesaplanmış metrik tabloları, ROC, karmaşıklık ve kayıp grafikleri
└── visualizations/          # Önceden hesaplanmış grup farkı, açıklanabilirlik ve konnektogram görselleri
```

---

## MLP İyileştirmesi: MLP ve MLP_v2 Karşılaştırması

Bu bölüm yalnızca MLP modelindeki iyileştirmeyi anlatır; diğer modeller ve sonuçlar değişmemiştir. Temel `MLP` karşılaştırma için korunmuş, yanına iyileştirilmiş sürüm `MLP_v2` eklenmiştir (`neuroconnect/mlp.py`).

### Ne değişti?

Temel MLP 19.900 bağlantının tamamını alıp yaklaşık 600 eğitim örneğine karşı yaklaşık 2,56 milyon ağırlık öğrenmeye çalışır; bu, aşırı öğrenmeye çok açıktır. `MLP_v2` aynı ileri beslemeli mimari ailesindendir, ancak daha küçük ve daha güçlü düzenlileştirilmiştir:

| | MLP (temel) | MLP_v2 (iyileştirilmiş) |
| :--- | :--- | :--- |
| Girdi | 19.900 bağlantının tamamı | Yalnızca eğitim setinde seçilen en ayırt edici 2000 bağlantı (t-testi) |
| Katmanlar | Dense 128 → 64 → 1 | Dense 64 → 32 → 1 |
| Parametre sayısı | ~2,56 milyon | ~130 bin |
| Düzenlileştirme | Dropout (0.5) | Dropout (0.5) + L2 + Batch Normalization + Gaussian girdi gürültüsü |
| Kayıp | Standart | Sınıf ağırlıklı |
| Eğitim | Sabit öğrenme hızı, val. kaybına göre erken durdurma | Öğrenme hızı azaltma, val. AUC'sine göre erken durdurma |
| Model sayısı | 1 | 5 farklı tohumla eğitilen modelin olasılık ortalaması |

Öznitelik seçimi, standardizasyon ve karar eşiği yalnızca eğitim (ve doğrulama) kişilerine fit edilir; test verisine sızıntı yoktur.

### Değerlendirme yöntemi

Sabit %15'lik test bölünmesi yalnızca 129 kişi içerdiğinden AUC farkları gürültülüdür (%95 güven aralığı yaklaşık ±0.08). Bu nedenle model karşılaştırması ayrıca 856 katılımcının tamamında **5 katlı çapraz doğrulamanın 3 kez tekrarı (15 kat)** ile yapılmıştır (`python -m neuroconnect cv`). Her katta ön işleme yalnızca o katın eğitim kişilerine fit edilir.

### Sonuçlar

| Değerlendirme | Model | ROC-AUC | Doğruluk | Macro-F1 |
| :--- | :--- | :---: | :---: | :---: |
| Çapraz doğrulama (15 kat, ort. ± std) | MLP | 0.701 ± 0.039 | 0.641 | 0.631 |
| Çapraz doğrulama (15 kat, ort. ± std) | **MLP_v2** | **0.716 ± 0.041** | **0.651** | **0.645** |
| Sabit test bölünmesi (n = 129) | MLP | 0.729 | 0.628 | 0.625 |
| Sabit test bölünmesi (n = 129) | **MLP_v2** | **0.752** | **0.690** | **0.684** |

Eşik, doğrulama kümesinde Youden J ile seçilmiştir; AUC eşikten bağımsızdır.

### Yorum

`MLP_v2`, hem çapraz doğrulamada hem sabit bölünmede temel MLP'den sayısal olarak daha iyi sonuç vermiştir (çapraz doğrulamada AUC +0.015, doğruluk +0.010), ağ ~20 kat daha az parametreyle çalışmaktadır ve tek bir bölünmeye değil 15 kata dayanan bir değerlendirmeyle ölçülmüştür. Ancak çapraz doğrulamadaki AUC farkı istatistiksel olarak anlamlı değildir (düzeltilmiş eşleştirilmiş t-testi, $p = 0.51$); bu nedenle sonuç "MLP_v2 kanıtlanmış biçimde daha iyi" değil, "daha küçük ve daha düzenlileştirilmiş bir ağ, en az temel MLP kadar iyi ve sayısal olarak biraz daha iyi" şeklinde okunmalıdır. Sabit bölünmedeki daha büyük fark (0.752) şanslı bir bölünmenin etkisi olabilir. Merkez uyumlaştırma (`MLP_v2_site`) ve zaman serisi kesitleriyle veri artırma (`MLP_v2_site_aug`) denenmiş, çapraz doğrulamada anlamlı ek kazanç sağlamamıştır.

```bash
python -m neuroconnect train --skip-cnn   # MLP ve MLP_v2'yi (ve diğer modelleri) eğitir
python -m neuroconnect evaluate
python -m neuroconnect cv                 # tekrarlı çapraz doğrulama
```

---

## SVM İyileştirmesi ve Overfitting Önlemleri: SVM ve SVM_v2 Karşılaştırması

Bu bölüm, ABIDE I (C-PAC CC200) veri seti üzerinde (`n ≈ 600–685` eğitim örneği, `p = 19.900` fonksiyonel bağlantı özniteliği) aşırı öğrenmeyi (overfitting), veri sızıntısını (data leakage) ve sınıf dengesizliği yanlılığını önlemek için geliştirilen iyileştirilmiş **`SVM_v2`** modülünü (`neuroconnect/svm.py`) özetler. Temel `SVM` karşılaştırma için korunmuştur.

### Temel SVM'deki Sorunlar ve Alınan Önlemler

| Sorun / Risk | Temel `SVM` | İyileştirilmiş `SVM_v2` (`neuroconnect/svm.py`) |
| :--- | :--- | :--- |
| Yüksek boyut / aşırı öğrenme ($p \gg n$) | Varsayılan RBF (`C=1.0`); eğitim AUC `0.999`, destek vektör oranı `%98.0` | Güçlü L2 düzenlileştirmeli **Doğrusal SVM** (tam BLAS Gram çözücü + primal ağırlık çıkarımı) |
| Hiperparametre ve ölçekleme sızıntısı | Sabit hiperparametre, iç doğrulama yok | **Sızıntısız İç İçe Çapraz Doğrulama (Nested CV)**: `StandardScaler` her iç katta yalnızca iç-eğitim kümesine fit edilir; $C$ ızgarası (`1e-5`–`3e-3`) iç 5-katlı ROC-AUC ile seçilir |
| Overfitting'e karşı kararlılık | Yok | Eşitlik durumunda daha küçük $C$ (daha güçlü L2 cezası) seçilir; düzenlileştirme eğrisi, öğrenme eğrisi ve karıştırılmış etiket permütasyon testiyle denetlenir |
| Sınıf dengesizliği (%53.5 Kontrol / %46.5 ASD) | `class_weight=None` (Duyarlılık `0.543`, Özgüllük `0.777`) | `class_weight="balanced"` (Duyarlılık `0.672`, Özgüllük `0.706`) |
| Olasılık kalibrasyonu | LIBSVM dahili `probability=True` | Eğitim içi out-of-fold **monotonik Platt kalibrasyonu** (ROC-AUC sıralamasını birebir korur) |
| Açıklanabilirlik | RBF çekirdeğinde doğrudan yorumlanamaz | Yalnızca eğitim verisinden hesaplanan **Haufe aktivasyon örüntüleri** ($\text{Cov}(X_{\text{train}})w$) |

> **Öznitelik seçimi ve PCA denemesi:** 15 katlı çapraz doğrulamada tek değişkenli Welch $t$-testi ile öznitelik eleme (`top-k = 500..5000`, AUC `0.696–0.730`) ve PCA (`64–256`, AUC `0.694`) tüm bağlantılar üzerinde güçlü L2 düzenlileştirmeli Doğrusal SVM'den (`0.751–0.759`) daha düşük performans vermiştir; çünkü ASD bağlantı farkları beynin geneline yayılmıştır ve L2 cezası gürültülü kenarları bilgi kaybı olmadan yumuşatır.

### Sonuçlar (ABIDE I, $N = 856$, $p = 19.900$)

| Değerlendirme | Model | Eğitim AUC | Test ROC-AUC | Eğitim–Test Farkı | Doğruluk | Macro-F1 | Duyarlılık | Özgüllük | Destek Vektör % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 15 katlı tekrarlı CV (5×3) | Temel `SVM` (RBF, C=1) | 0.999 | 0.725 ± 0.036 | 0.274 | 0.668 | 0.658 | 0.543 | 0.777 | %98.0 |
| 15 katlı tekrarlı CV (5×3) | **`SVM_v2` (Nested-CV Doğrusal)** | **0.985** | **0.751 ± 0.029** | **0.234** | **0.690** | **0.688** | **0.672** | **0.706** | **%87.2** |
| 18 merkez LOSO (görülmeyen merkez) | Temel `SVM` (RBF, C=1) | — | 0.719 (min 0.487) | — | 0.654 | — | — | — | — |
| 18 merkez LOSO (görülmeyen merkez) | **`SVM_v2` (Nested-CV Doğrusal)** | — | **0.750 (min 0.526)** | — | **0.666** | — | — | — | — |
| Sabit test bölünmesi ($n = 129$, eşik 0.50) | Temel `SVM` | — | 0.710 [0.613, 0.799] | — | 0.674 | 0.669 | 0.583 | 0.754 | — |
| Sabit test bölünmesi ($n = 129$, eşik 0.50) | **`SVM_v2` (Nested-CV Doğrusal)** | 0.996 | **0.778 [0.691, 0.852]** | 0.218 | **0.736** | **0.731** | **0.633** | **0.826** | %88.3 |

- **Veri sızıntısı doğrulaması (Permütasyon testi):** Rastgele karıştırılmış etiketlerle çalıştırılan 5 katlı Nested CV `SVM_v2` ortalama AUC değeri **`0.520 ± 0.046`** (şans düzeyi `0.50`) çıkmıştır; ayrıca birim testleri (`tests/test_svm.py`) doğrulama/test verisinin eğitim parametrelerine sıfır etkisi olduğunu doğrular.
- **İstatistiksel not:** 15 katlı tekrarlı CV'de `SVM_v2` tüm metriklerde (AUC `+0.026`, Macro-F1 `+0.031`, daha düşük standart sapma `±0.029`) ve 18 merkezli LOSO'da (`+0.031`, 18/18 merkezde `> 0.50`) temel `SVM`'yi tutarlı biçimde geçmiştir; muhafazakâr Nadeau-Bengio düzeltilmiş eşleştirilmiş $t$-testi $p = 0.132$ verirken sabit test bölünmesindeki şanstan yükseklik testi $p = 2.78 \times 10^{-8}$'dir. Merkez uyumlaştırma (`SVM_v2_site`, sabit test AUC `0.759`) ek kazanç getirmemiştir.

### SVM Komutları ve Üretilen Çıktılar

```bash
uv run neuroconnect train --svm-only               # Dummy, SVM, SVM_v2 ve SVM_v2_site eğitimi
uv run neuroconnect svm-diagnostics                # Overfitting grafikleri, permütasyon testi ve Haufe haritası
uv run neuroconnect site-test                      # 18 merkezli LOSO (SVM ve SVM_v2)
uv run neuroconnect cv --models SVM SVM_v2 LogReg  # 15 katlı tekrarlı çapraz doğrulama
```

Üretilen tanılama çıktıları: `analysis/svm_regularization_curve.png`, `analysis/svm_learning_curve.png`, `analysis/svm_overfitting_audit.png`, `analysis/svm_cv_comparison.csv`, `analysis/svm_test_evaluation.csv`, `analysis/svm_diagnostics.json`, `analysis/site_holdout_svm_v2.csv`, `analysis/confusion_SVM_v2.png`, `visualizations/svm_importance.png` ve `visualizations/svm_important_edges.csv`.

---

## CNN İyileştirmesi: CNN, CNN_2D ve BrainNetCNN Karşılaştırması

Bu bölüm, ABIDE I (C-PAC CC200) veri seti üzerinde temel `CNN` modelinin şans düzeyinde kalmasının nedenlerini ve bunun yerine geliştirilen iki konnektom odaklı evrişimli mimariyi (`CNN_2D` ve `BrainNetCNN`, `neuroconnect/cnn.py`) özetler. Temel `CNN` karşılaştırma için korunmuş, diğer modellerin önceden hesaplanmış çıktıları (`analysis/analysis.csv` vb.) değiştirilmemiştir.

### Temel CNN'deki Sorunlar ve Alınan Önlemler

Temel `CNN`, ham (ölçeklenmemiş) $200 \times 200$ matrisi doğrudan $3 \times 3$ `Conv2D` ve `GlobalAveragePooling2D` katmanlarından geçirir. Ancak fonksiyonel bağlantı matrislerinde komşu satır/sütun indeksleri anatomik komşuluğu temsil etmediği ve küresel ortalama havuzlama tüm ROI konum bilgisini yok ettiği için model çoğunluk sınıfına çöker (AUC $\approx 0.50$).

| Özellik | Temel `CNN` | `CNN_2D` (iyileştirilmiş 2B) | `BrainNetCNN` (E2E → E2N → N2G) |
| :--- | :--- | :--- | :--- |
| Girdi | Ham $200 \times 200$ Fisher-z matrisi | Eğitim setine fit edilmiş standartlaştırılmış matris + hiyerarşik ROI sıralaması | Eğitim setine fit edilmiş standartlaştırılmış simetrik matris (ROI sırasından bağımsız) |
| Mimari | `Conv2D(16, 32)` → `GlobalAveragePooling2D` → `Dense(32)` | 3 blok strided `Conv2D(16, 32, 64)` → konum koruyan havuzlama → `Dense(32)` | Çapraz konnektom katmanları: `EdgeToEdge(16)` → `E2N(32)` → `N2G(32)` (Kawahara vd., 2017) |
| Parametre sayısı | 5.889 | 74.993 | 313.953 |
| Düzenlileştirme | Yalnızca son katmanda `Dropout(0.5)` | `BatchNorm` + `LeakyReLU` + `SpatialDropout2D(0.3)` + `L2(1e-3)` + Gaussian gürültü (`0.2`) + `Dropout(0.5)` | `BatchNorm` + `LeakyReLU` + `SpatialDropout2D(0.3)` + `L2(1e-3)` + Gaussian gürültü (`0.2`) + `Dropout(0.5)` |
| Sınıf dengesizliği / Eğitim | Sınıf ağırlığı yok, `val_loss` erken durdurma, 1 model | Sınıf ağırlıklı kayıp, `val_auc` erken durdurma, `ReduceLROnPlateau`, 3 tohum topluluğu | Sınıf ağırlıklı kayıp, `val_auc` erken durdurma, `ReduceLROnPlateau`, 3 tohum topluluğu |

Standardizasyon, hiyerarşik ROI sıralaması (yalnızca `CNN_2D` için) ve karar eşiği (Youden J) yalnızca eğitim/doğrulama katılımcılarına fit edilir; test verisine sızıntı yoktur.

### Sonuçlar (ABIDE I, $N = 856$, CC200)

| Değerlendirme | Model | ROC-AUC | Doğruluk | Macro-F1 | Duyarlılık | Özgüllük | İstatistiksel Test |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 15 katlı tekrarlı CV (5×3, `members=1`) | Temel `CNN` | 0.506 ± 0.057 | 0.493 | 0.444 | 0.506 | 0.483 | Referans |
| 15 katlı tekrarlı CV (5×3, `members=1`) | `CNN_2D` | 0.543 ± 0.067 | 0.537 | 0.516 | 0.429 | 0.631 | +0.037 ($p = 0.424$) |
| 15 katlı tekrarlı CV (5×3, `members=1`) | **`BrainNetCNN`** | **0.701 ± 0.057** | **0.637** | **0.630** | **0.648** | **0.627** | **+0.195 ($p = 5.63 \times 10^{-4}$)** |
| Sabit test bölünmesi ($n = 129$, 3'lü topluluk) | Temel `CNN` | 0.503 [0.399, 0.603] | 0.550 | 0.510 | 0.283 | 0.783 | $p = 0.476$ |
| Sabit test bölünmesi ($n = 129$, 3'lü topluluk) | `CNN_2D` | 0.588 [0.488, 0.690] | 0.620 | 0.588 | 0.367 | 0.841 | $p = 0.043$ |
| Sabit test bölünmesi ($n = 129$, 3'lü topluluk) | **`BrainNetCNN`** | **0.770 [0.679, 0.846]** | **0.729** | **0.724** | **0.650** | **0.797** | **$p = 6.41 \times 10^{-8}$** |

> **Yorum:** Standart $3 \times 3$ uzamsal evrişimleri iyileştirmek (`CNN_2D`) yalnızca sınırlı bir artış sağlamıştır (15 katlı CV'de +0.037 AUC, düzeltilmiş eşleştirilmiş $t$-testi $p = 0.424$). Buna karşılık bağlantı matrisinin satır/sütun topolojisi üzerinde çalışan **`BrainNetCNN`**, 15 katlı tekrarlı CV'de temel `CNN`'i **+0.195 AUC** ile istatistiksel olarak anlamlı biçimde geçmiş (Nadeau-Bengio düzeltilmiş eşleştirilmiş $t$-testi, $t = 4.44$, $p = 5.63 \times 10^{-4}$; varsayılan 0.50 eşiğinde doğruluk `0.647`, Macro-F1 `0.632`), sabit test bölünmesinde de 3'lü topluluk ile **0.770** ROC-AUC'ye ulaşmıştır.

### CNN Komutları ve Üretilen Çıktılar

```bash
uv run neuroconnect train
uv run neuroconnect evaluate --prefix cnn_ --models MLP CNN MLP_v2 CNN_2D BrainNetCNN
uv run neuroconnect cv --models CNN CNN_2D BrainNetCNN --splits 5 --repeats 3 --members 1 --prefix cnn_
uv run neuroconnect cnn-explain --model BrainNetCNN --top-k 20 --prefix cnn_
```

Üretilen CNN çıktıları (diğer modellerin dosyalarıyla çakışmaması için `cnn_` ön ekli): `analysis/cnn_test_evaluation.csv`, `analysis/cnn_cv_folds.csv`, `analysis/cnn_cv_summary.csv`, `analysis/cnn_roc.png`, `analysis/cnn_confusion_*.png`, `analysis/cnn_loss_*.png`, `visualizations/cnn_importance.png` ve `visualizations/cnn_important_edges.csv`.

---

## Kaynaklar ve Teşekkür

- Veri kaynağı: [ABIDE Preprocessed (Preprocessed Connectomes Project)](http://preprocessed-connectomes-project.github.io/abide/), [Nilearn](https://nilearn.github.io/) aracılığıyla indirilmektedir.
- Orijinal depo: [yarendeniztezcan/NeuroConnectAI](https://github.com/yarendeniztezcan/NeuroConnectAI).
