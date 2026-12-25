# CV Matcher: CV eşleştirme ve düzeltme

Bitirme projesi. Aday CV'sini yükler, bir iş ilanıyla karşılaştırır, satır satır düzeltme önerisi alır ve
düzeltilmiş CV'yi Word ya da PDF olarak indirir. Üyelik yoktur; CV'ler diske kaydedilmez.

## Çalıştırma (Windows)

1. `kurulum.bat`: yalnız ilk seferde. Python 3.12 ve Node.js gerekir.
2. `baslat.bat`: sunucuyu açar, tarayıcıda http://127.0.0.1:8010 adresine gider.

CV düzeltme için [Ollama](https://ollama.com) ve bir model gerekir: `ollama pull qwen3:4b-instruct`.
Ollama yoksa analiz ve puanlama yine çalışır.

Sitede **Yerel / API** seçimi vardır; varsayılan Yerel'dir ve hiçbir metin dışarı gitmez. API seçeneği için `.env.example` dosyasını `.env` olarak kopyalayıp `OPENROUTER_API_KEY` yaz.
Bu durumda CV metni OpenRouter'a gönderilir; servis yanıt vermezse iş yerel modelle tamamlanır; arayüz hangisinin kullanıldığını üstte yazar.

**Depoda olmayan dosyalar.** Eğitilmiş modeller (`models/`, yaklaşık 600 MB) ve ilan verisi
(`data/processed/*.jsonl`) boyut ve içerik nedeniyle depoya konmadı. Siteyi başka bir bilgisayarda çalıştırmak için
bu klasörleri ayrıca kopyala.

## Nasıl çalışıyor?

| Adım | Yöntem | Kod |
|---|---|---|
| CV okuma (PDF, DOCX, TXT) | Kural tabanlı ayrıştırma | `src/parsing/cv_parser.py`, `document.py` |
| Pozisyon tahmini (15 sınıf) | TF-IDF + kalibre Linear SVM | `src/matching/cv_evaluator.py` |
| İlana uyum puanı | Aşağıdaki formül | `src/matching/cv_evaluator.py`, `trained.py` |
| Biçim / ATS kontrolü | Adlandırılmış kontroller | `src/parsing/analyzer.py` |
| CV düzeltme | Yerel dil modeli + uydurma denetimi | `src/cv/improver.py` |
| AI önerileri (ilan gerekmez) | Dil modeli + satıra dayandırma denetimi | `src/cv/advisor.py` |
| Uygun ilanları sıralama | Bi-encoder + cross-encoder | `src/matching/semantic.py` |

    Uyum puanı = 0,50 × öğrenilmiş model (XGBoost + Siamese MLP)
               + 0,30 × anlam benzerliği (çok dilli MiniLM)
               + 0,20 × beceri kapsaması

**Uydurma denetimi.** Dil modelinin her önerisi kodla denetlenir. Satırda olmayan sayı, CV'de olmayan beceri
ya da CV'de geçmeyen çok sayıda yeni ifade içeren, bir bilgiyi silen veya satırı fazla uzatan öneriler
kullanıcıya gösterilmeden elenir. Denetim her anlam kaymasını yakalayamaz; son kararı kullanıcı verir.

**AI önerileri.** CV yüklenince ilan olmasa da başlar. Model üç kısa soruda belirsiz satırları, güçlü satırları ve
uygun pozisyonları yazar. Ad, e-posta ve telefonun bulunduğu üst bölüm modele gönderilmez (CV'de bölüm başlıkları
varsa). Yanlış satırı gösteren ya da CV'de olmayan bir sayı veya beceri söyleyen öneriler elenir.

## Model sonuçları (test verisi, `docs/tez_ciktilari`)

| Model | Doğruluk | Makro F1 | Diğer |
|---|---|---|---|
| Pozisyon sınıflandırma, Linear SVM (sitede kullanılan) | 0,914 | 0,903 | ROC-AUC 0,992 |
| Uyum modeli, XGBoost + Siamese MLP (3 sınıf) | 0,508 | 0,437 | Spearman 0,357 |

## Sınırlar

- Uyum modelinin doğruluğu orta düzeydedir; puan bir ön eleme göstergesidir.
- Pozisyon modeli yalnız 15 pozisyon tanır ve çoğunlukla İngilizce CV'lerle eğitildi.
- Beceriler sabit bir listeyle aranır; listede olmayan beceri görülmez.
- Taranmış (görüntü) PDF'ler okunamaz.
- `data/processed/jobs.jsonl` içindeki 296 ilan Temmuz 2026'da toplandı.

## Geliştirme

```powershell
& "$env:USERPROFILE\.venvs\cvfinal\Scripts\python.exe" -m uvicorn src.api.main:app --port 8010 --reload
cd frontend; npm run dev      # http://localhost:5173
& "$env:USERPROFILE\.venvs\cvfinal\Scripts\python.exe" -m pytest
```

Proje `cv-matcher` deposundan türetildi. `scripts/` altındaki veri toplama ve eğitim betikleri oradan gelir ve
site çalışırken kullanılmaz. scikit-learn sürümü (1.6.1) modellerin kaydedildiği sürümdür; değiştirme.
