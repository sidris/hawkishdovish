# Analiz Laboratuvarı

Bu dal, mevcut on bir sekmeyi korur. Son sekmede **Karşılaştırmayı aç** seçildiğinde yalnızca güncel sürümün cümle önbelleği ve kaynak kayıtları okunur. Şema değişikliği, model indirme ve otomatik API çağrısı yoktur. Sekmeyi kapatmak eski davranışa dönmek için yeterlidir. Mevcut rapor ve Dashboard eski hesapla devam eder.

## İlk kontrol

1. Mevcut uygulamanın bağımlılıkları ve gizli ayarlarıyla ayrı bir test dağıtımı kullanın. `python -m unittest test_ppk_lab` sentetik kayıtlar ve taklit API yanıtlarıyla çalışır. Uygulamayı `streamlit run app.py` ile açın.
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

OpenAI ve Gemini için Chat Completions ve JSON nesnesi desteği, Claude için Messages API desteği olan bir model kimliği seçin. Yalnızca güvendiğiniz kullanıcıların erişebildiği dağıtımlarda etkinleştirin. Uygulamaya giriş yapan kullanıcılar seçtikleri servislere ücretli istek başlatabilir. Sağlayıcı tarafında harcama sınırı uygulayın. Gönderim öncesi metinleri denetleyin.

Aynı metin, talimat ve model için geçerli yanıt oturumda tekrar kullanılır. Yeni oturum yeniden ücret doğurabilir. Kanıt numarası ve biçim kontrolü yorumun ekonomik doğruluğunu garanti etmez. Önceki metin yoksa değişim alanı boş kalır. Üç geçerli ton, en az altı ABG eşleşmesi ve iletişim puanı varsa birleşik endeks hesaplanır. Ölçek −100 ile +100 arasındadır. Ağırlıklar deneysel olup üretim skoruna aktarılmaz.

## Piyasa testi

CSV şablonunu indirin. Bir satır bir kayıt kimliğine karşılık gelir. Virgülle ayrılmış dosyada ondalık nokta kullanın. İndirim negatif, artış pozitiftir. Gerçekleşen değişim eksi karar öncesi beklenti sürprizi verir. Her dosyada tek varlık ve aynı birim kullanın. Tepkiyi açıklama öncesi son değer ile ilgili dakika sonundaki değer arasındaki fark olarak girin. Olmayan verileri boş bırakın.

Genişleyen pencerede ilk 12 eksiksiz kayıttan sonra her adımda yalnızca geçmiş gözlemlerle iki doğrusal model kurulur. Tam sütun rankı sağlanmayan dönemler atlanır. Düşük hata tek başına işlem kârlılığı veya nedensellik göstermez. Veri akışı otomatik değildir.

## Geri alma

Sekmeyi kapatın veya önceki uygulama sürümüne dönün. Laboratuvar Supabase'e yazmadığı için veri göçü gerektirmez.
