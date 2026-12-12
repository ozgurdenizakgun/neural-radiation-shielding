# Heterojen zırh için Geant4 tabanlı vekil model

Durum: FAZ 1 ve FAZ 2 hazır, veri seti üretiliyor. FAZ 3 ve FAZ 4 kodu yazıldı ve sınandı;
tam veriyle eğitim henüz yapılmadı, bu yüzden model başarımı hakkında sonuç yoktur.

## Derleme ve çalıştırma

Gereken: Geant4 >= 11.0 (MT), HDF5 (C), CMake >= 3.20. Bu makinede hepsi `geant4` ortamında.
Program ortam etkinken çalıştırılmalıdır; fizik verisi yollarını aktivasyon ayarlar.

```bash
micromamba activate ~/micromamba/envs/geant4
cmake -S . -B build && cmake --build build -j
cd build && ./shieldsim -m macros/gamma_pb_pe.mac -o gamma
```

`./shieldsim -h` seçenekleri listeler; `-m` verilmezse etkileşimli görünüm açılır.

## Geometri komutları (`/run/initialize` öncesinde)

| Komut | Anlamı |
|---|---|
| `/shield/addLayer G4_Pb 20 mm [yoğunluk g/cm3]` | Demet sırasında katman ekler |
| `/grid/lateralVoxels 16 16` | nx, ny |
| `/grid/voxelSize 10 10 5 mm` | dx, dy, dz |
| `/grid/symmetry d4` | 8 oktant ortalaması (varsayılan `none`); kaynak eksende ve D4 simetrik olmalı |
| `/phantom/material G4_WATER`, `/phantom/depth 200 mm` | Fantom |
| `/world/upstream 50 cm` | Zırhın önündeki en az hacim |

Malzemeler: tüm NIST adları, `B4C`, `PE_B4C_<kütlece %>`. Zırhın ön yüzü z = 0'dadır.
Katman kalınlıkları dz'nin tam katı olmalıdır, aksi halde program hata verip durur.
Her senaryo ayrı süreçte koşar.

## Çıktılar (tümü birincil parçacık başına)

`<ad>.h5`
- `voxels/{edep,dose,flux_gamma,flux_neutron}` ve `_sem` (standart hata), `[D,H,W] = [z,y,x]`;
  önce zırh dilimleri (`n_shield_slices` adet), sonra fantom
- `slices/{z_mm,density_g_cm3,effective_z,electron_density_per_cm3,material}`
- kök öznitelikler: birincil sayısı, enerji dengesi, süreler, tohum, fizik listesi

`<ad>.root`: çıkış düzleminde +z yönlü foton/nötron enerji ve enerji-açı histogramları;
`--phase-space` ile `phase_space` TTree'si.

## Doğrulama (Geant4 11.5.0, G4NDL 4.7.1)

| Kontrol | Sonuç | Referans |
|---|---|---|
| Pb, 661.7 keV, saçılmamış demet | 0.1097 ± 0.0002 cm²/g | ~0.110 (NIST tablosundan ara değer) |
| Su, 661.7 keV | 0.0857 ± 0.0002 cm²/g | ~0.086 (NIST tablosundan ara değer) |
| Foton enerji dengesi | 1.000 | 1 |
| Cf-252 ortalama enerjisi | 2.309 MeV | 2.306 (Watt, analitik) |
| PE, 0.0253 eV: NIST / yoğunluk verilerek kurulan | 4.680 / 4.681 cm⁻¹ | birbirine eşit |
| D4 katlaması ve sonradan simetrize edilmiş aynı koşu | 1e-7 içinde aynı | aynı |
| 32x32 ve 1x1 yanal voksel, fantomda depolanan enerji | %0.2 fark (1 sigma içinde) | eşit |
| Standart hata (D4 dahil): iki tohum arası sapmanın std'si | 0.92-1.12 | 1 |
| 3 ve 10 iş parçacığı, aynı tohum | bit düzeyinde aynı | aynı |

## FAZ 2: veri hattı

Python ortamı: `micromamba create -f data_pipeline/environment.yml` (bu makinede kurulu: `shieldml`).
Geant4 ortamını betikler kendisi etkinleştirir.

```bash
micromamba activate ~/micromamba/envs/shieldml
python data_pipeline/generate_scenarios.py          # 400 gama + 200 nötron, LHS
caffeinate -i python data_pipeline/run_scenarios.py # Geant4 koşuları; kesilirse aynı komut sürdürür
python data_pipeline/preprocess.py                  # data/dataset.h5 (X, hedefler, belirsizlik)
```

- **Örneklem:** 1-4 katman, toplam 2-15 cm; Pb, W, beton, PE, PE + %5 ve %20 B4C; yoğunluk
  çarpanları; gama 0.5-3 MeV, nötron 0.5-14.1 MeV (monoenerjetik, log-düzgün). Gamada optik
  kalınlık en çok 6'dır: daha kalını varyans azaltma olmadan fantomda ölçülemez.
- **Koşucu:** Kısa bir ön koşuyla gürültüyü ölçüp parçacık sayısını hedefe göre seçer
  (gama %4, nötron %5 gürültü/işaret; senaryo başına en çok 1800 çekirdek-saniye).
- **Denetim:** çıkış kodu, parçacık sayısı, kaynak, boyut, sonlu değerler ve fotonda enerji dengesi.
- **Tensörler:** biçim ve kanal tanımları `preprocess.py` başında. Kanallar Z_eff, yoğunluk,
  etkileşim katsayısı ve saçılmamış kaynak akısıdır. Elektron yoğunluğu kanal değildir: yoğunluktan
  neredeyse türetilebilir, bor içeriğini de göstermez. PE ile PE + %5 B4C'nin Z_eff'i 5.444 / 5.437
  iken termal soğurması 0.027 / 1.645 cm⁻¹'dir; bunu yalnızca etkileşim kanalı ayırt eder.

## FAZ 3: model

```bash
micromamba create -f environment-ml.yml && micromamba activate shieldnn
pytest                                   # veri hattı ve model testleri (Geant4 gerekmez)
python models/train.py --name unet       # runs/unet/best.pt, history.json
```

- **Ağ** (`models/unet3d.py`): 3B Residual U-Net + Squeeze-and-Excitation, 3.9 M parametre.
  Parçacık türü ve enerji her bloğa FiLM ile girer. Darboğazdan ayrı bir başlık spektrumu verir.
- **Simetri:** çıktı D4 üzerinde ortalanır; simetri öğrenilmez, garanti edilir. Girdiler zaten
  simetrik olduğundan döndürme/yansıtma ile veri artırmanın burada etkisi olmazdı.
- **Kayıp** (`models/losses.py`): Monte Carlo hatasına göre ağırlıklı log-doz (Huber), arayüzler
  için komşu voksel farkı, zırh ve fantomda Geant4'ün verdiği depolanan enerji, spektrum.

Hızlı kontrol: `python models/train.py --smoke-test` eldeki en çok 5 örnekle 2 adım atıp durur.

## FAZ 4: fiziksel doğrulama

```bash
python evaluation/evaluate.py runs/unet/best.pt              # doğrulama bölümü (geliştirme)
python evaluation/evaluate.py runs/unet/best.pt --split test # yalnızca en sonda, bir kez
python evaluation/attenuation.py plan --material G4_Pb --energy 0.6617     # HVL/TVL serisi
python evaluation/attenuation.py compare runs/unet/best.pt --material G4_Pb --energy 0.6617
```

Birden çok checkpoint verilirse Deep Ensemble, varsayılan olarak da MC Dropout uygulanır.

- **3D gamma index (%3 / 5 mm, global, eşik %10):** referans Geant4'tür. Yanal voksel (10 mm) mesafe
  ölçütünden büyük olduğundan model dozu 1 mm adımla ara değerlenir; zırhta katmanlar ayrı aranır.
- **Gürültü tavanı:** model kusursuz olsaydı Geant4 gürültüsü yüzünden beklenecek geçme oranı.
  Model kendi tahminini doğru varsayarak hesaplanır; sonuç %100 yerine bu değerle kıyaslanmalıdır.
- **Basit model:** komşularını görmeyen ikinci derece regresyon. U-Net onu geçmek zorundadır.
- **Ayrıca:** derinlik-doz ve yanal profiller, arayüz/iç bölge hatası, depolanan enerji, spektrum,
  belirsizlik kalibrasyonu ve şekiller (en kötü ve ortanca senaryo).
- **Hızlanma:** Geant4 CPU süresi / ağın çıkarım süresi. Girdi tensörünün hazırlanması dahil
  değildir ve Geant4 süresi %4-5 gürültü hedefine karşılık gelir; hedef değişirse oran da değişir.
- **HVL/TVL** geniş demet içindir, dar demet ln2/mu değerinden büyük çıkması beklenir.

## Bilinmesi gerekenler

- **Nötronda enerji kaynak enerjisiyle sınırlı değildir.** Yakalama tepkimeleri bağlanma enerjisi
  açığa çıkarır; `neutron_composite.mac` için (depolanan + kaçan)/kaynak = 1.46. 9.8 MeV'lik pilot
  senaryosunda (n0173) ise 0.93: oran 1'in altına da inebiliyor, büyük olasılıkla (n,2n) yüzünden. Enerji cezası kaynak enerjisine değil, Geant4'ün
  verdiği depolanan enerjiye (`energy_MeV`) bağlanmalıdır.
- **Akı `G4PSCellFlux` ile ölçülür.** `--flux passage`, `G4PSPassageCellFlux` kullanır; bu kestirici
  voksel içinde doğan ve soğurulan izleri saymaz, Cs-137 koşusunda Pb içindeki gama akısını %22
  düşük verdi.
- **Yoğunluğu değiştirilen polietilen S(alpha,beta) verisini sessizce kaybeder.** Geant4 bu veriyi ada
  göre eşler; `BuildMaterialWithNewDensity` ile kurulan PE'de 0.0253 eV zayıflama katsayısı 4.68'den
  2.65 cm⁻¹'e düştü. `MaterialFactory` hidrojeni `TS_H_of_*` adıyla kurarak bunu önler.
- D4 simetrisi 5 mm ızgaraya göre gama hatasını aynı sürede %21.4'ten %4.5'e indirdi: varyansta
  yaklaşık 22 kat (kuramsal üst sınır 32). Köşegen voksellerin yalnızca 4 eşi vardır.
- Çıkış spektrumu fantomdan geri saçılanları da içerir. HVL/TVL için
  `/phantom/material G4_Galactic` kullanın.
- Kısa ömürlü aktivasyon ürünlerinin bozunması doza dahildir. Geant4 uzun ömürlü çekirdekleri
  varsayılan olarak bozundurmaz: `/gps/ion 27 60` (Co-60) ve `55 137` (Cs-137) sıfır doz verir.
  Bu yüzden kaynak makroları doğrudan gama çizgilerini kullanır.
- `cf252_beam.mac` yalnızca nötronları içerir, fisyon gamaları yoktur.
