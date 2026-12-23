# Analiz Laboratuvarı

Bu dal, mevcut on bir sekmeyi korur. Son sekmede **Karşılaştırmayı aç** seçildiğinde yalnızca güncel sürümün cümle önbelleği ve kaynak kayıtları okunur. Dil modeli sonuçları için ayrı bir arşiv okunur. Sayfa açıldığında ücretli model çağrısı yapılmaz. Sekmeyi kapatmak eski davranışa dönmek için yeterlidir. Mevcut rapor ve Dashboard eski hesapla devam eder.

## İlk kontrol

1. Mevcut uygulamanın bağımlılıkları ve gizli ayarlarıyla ayrı bir test dağıtımı kullanın. `python -m unittest test_ppk_lab test_ppk_cost` sentetik kayıtlar ve taklit API yanıtlarıyla çalışır. Uygulamayı `streamlit run app.py` ile açın.
2. Aynı kaynağı ve karar tarihini seçin. Kimlik, tarih, metin özeti, olasılıklar ve cümle bütünlüğü uymayan kayıtlar hesap dışında kalır. Eksik önceki kayıt varsa değişim boş kalır. TCMB, TCMB PPK, TCMB PPK Kararı ve TCMB PPK Ara Kararı tek seridir. Ara kararlar kronolojiye dahildir. Özgün kaynak adı dışa aktarılır.
3. **Ham** tüm cümleleri, **Karar hariç ham** ise faiz kararları dışındaki cümleleri kullanır. **İletişim** nötr olasılığı en az %60 olan cümleleri sıfır sayar. Diğerlerinde nötr en yüksekse veya mutlak fark 0,20 altındaysa çekimser kalır. Koşullu makroihtiyati tedbirleri incelemeye ayırır. Çekimser ve incelemeye ayrılan cümleler paydaya girmez. Kapsamı kontrol edin.
4. Karar, yönlendirme ve metin eşleştirme kuralları yaklaşık sonuç verir. İngilizce karar metinleri esas alınmıştır. İki dilin eşdeğerliği sınanmadı. Faiz değişimi tanınmazsa sayı boş bırakılır. Aynı tarihte mükerrer kayıtlar karşılaştırmayı durdurur.
5. Uzman karşılaştırmasında tekil cümle başına çoğunluk kullanılır. Beraberlikler atlanır. Her cümle ilk görüldüğü tarihte yer alır. İlk yaklaşık %70 içinde 117 eşik çifti makro F1 ile karşılaştırılır. Eşitlikte doğruluk ve ardından önceki eşiklere yakınlık tercih edilir. Sonraki toplantılar test için ayrılır. Çekimser tahminler hata sayılır. Ayarlı seri ayrı tutulur ve piyasa testine dahil edilmez.

## İsteğe bağlı API bağlantıları

Streamlit Secrets içinde aşağıdaki alanları **ilk [tablo] başlığından önce** kök seviyeye veya sunucu ortam değişkenlerine ekleyin. Kullanmadığınız sağlayıcıları boş bırakın. Gerçek anahtarları Git'e eklemeyin.

```toml
PPK_OPENAI_KEY = ""
PPK_OPENAI_MODEL = ""
PPK_CLAUDE_KEY = ""
PPK_CLAUDE_MODEL = ""
PPK_GEMINI_KEY = ""
PPK_GEMINI_MODEL = ""
```

## Yönetici ve kalıcı arşiv

Sadece test dağıtımında kullanın. Supabase SQL Editor içinde ppk_ledger.sql dosyasını bir kez çalıştırın. Bu işlem ppk_lab_v1 şemasını ve public.ppk_lab_ledger_v1 işlevini oluşturur. Ana veri tablolarına yazmaz. Önceki oturumların geçici yanıtları aktarılmaz. Yönetici ile uygulama parolaları farklı olmalıdır.

Sunucuda mevcut Supabase bağlantısının yetkisi yeterliyse ek ayar gerekmez. Erişim kapalı uyarısı alırsanız projenin SQL Editor ekranında `select token from ppk_lab_v1.config;` çalıştırın. Tek değeri kimseyle paylaşmadan yalnızca test dağıtımının Secrets alanına, ilk tablo başlığından önce `PPK_LEDGER_TOKEN = "..." ` olarak ekleyin. Uygulamaya yeni bir genel yönetici anahtarı eklemeyin.

Model kimliği boşsa OpenAI gpt-5.4-mini, Claude claude-haiku-4-5-20251001 ve Gemini gemini-3.1-flash-lite kullanılır. Anahtarsız ve bilinmeyen tarifeli hizmetler devre dışı kalır. API anahtarları yalnızca hizmetlerine gönderilir. Metinler yalnızca yönetici onayıyla iletilir. Giriş yapanlar analizleri ve kullanım dökümünü okuyabilir. Model gerekçeleri metinden alıntılar içerebilir.

### Bütçe

- Aylık UTC sınırı 5 USD. Bu tutar harcama talimatı değildir. İşlem başına varsayılan sınır 0,10 USD. Toplam 66 toplantı ve üç model en fazla 198 yeni çağrı oluşturur. Önce tek toplantıyı deneyin.
- Limit mikro dolar cinsindendir. Örneğin yalnızca laboratuvar limitini 2 USD yapmak için `update ppk_lab_v1.config set monthly_limit = 2000000 where singleton;` çalıştırın. Sıfır yeni çağrıları durdurur.
- Her çağrı öncesi tüm oturumlar için ortak rezervasyon yapılır. Girdi bayt sayısı artı 512 ve en fazla 1024 çıktı tokenı ile ihtiyatlı hesap yapılır. Sağlayıcı token sayısı bildirdiğinde standart tarife uygulanır. Kotalar, fiyat değişimi ve vergiler nedeniyle bu bir fatura garantisi değildir. Sağlayıcı tarafında da limit koyun.
- Standart metin tarifesi, milyon token başına giriş ve çıkış USD. OpenAI 0,75 ve 4,50. Claude 1 ve 5. Gemini 0,25 ve 1,50. Değişikliklerde ppk_cost.py içindeki RATES listesini güncelleyin.
- Her başarılı yanıt anında kaydedilir. Çalışma sürerken sekmeyi açık bırakın. Kesilirse aynı kapsamı yeniden başlatın. Metin çifti, model ve talimat değişmedikçe tekrar istek gönderilmez. Eski sürümler JSON arşivinde kalır.
- pending tamamlanmamış, uncertain sonucu belirsiz, invalid biçimi geçersiz anlamına gelir. Kullanım bilgisi yoksa rezervasyon korunur. Otomatik yeniden deneme yoktur. Bu kayıtları sağlayıcı kullanım dökümüyle kontrol edin. Ücretli işleme devam etmek için aynı kapsamı seçmek bu kayıtları atlar.

Kanıt numarası ve biçim kontrolü yorumun ekonomik doğruluğunu garanti etmez. Önceki metin yoksa değişim alanı boş kalır. Üç geçerli ton, en az altı ABG eşleşmesi ve iletişim puanı varsa birleşik endeks hesaplanır. Ölçek −100 ile +100 arasındadır. Ağırlıklar deneysel olup üretim skoruna aktarılmaz.

## Piyasa testi

CSV şablonunu indirin. Bir satır bir kayıt kimliğine karşılık gelir. Virgülle ayrılmış dosyada ondalık nokta kullanın. İndirim negatif, artış pozitiftir. Gerçekleşen değişim eksi karar öncesi beklenti sürprizi verir. Her dosyada tek varlık ve aynı birim kullanın. Tepkiyi açıklama öncesi son değer ile ilgili dakika sonundaki değer arasındaki fark olarak girin. Olmayan verileri boş bırakın.

Genişleyen pencerede ilk 12 eksiksiz kayıttan sonra her adımda yalnızca geçmiş gözlemlerle iki doğrusal model kurulur. Tam sütun rankı sağlanmayan dönemler atlanır. Düşük hata tek başına işlem kârlılığı veya nedensellik göstermez. Veri akışı otomatik değildir.

## Geri alma

Sekmeyi kapatın veya önceki uygulama sürümüne dönün. Arşiv ayrı kalır. Eski sürümlerde bütçe denetimi bulunmadığı için geri almadan önce test API anahtarlarını devre dışı bırakın.
