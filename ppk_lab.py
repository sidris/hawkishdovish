"""Isolated Streamlit view for PPK analysis."""
import hashlib
import json
import os
from statistics import median, mean as mean_tone

import pandas as pd
import streamlit as st

import ppk_analysis as analysis
import ppk_models as models


def setting(name):
    try:
        return st.secrets.get(name, os.getenv(name))
    except FileNotFoundError:
        return os.getenv(name)


def reviewers(before, after, communication, abg):
    st.subheader("Bağımsız model yorumları")
    data = models.payload(before, after)
    st.caption("İstekler ücretli olabilir. Yalnızca seçili sağlayıcılara güncel ve varsa önceki kararın numaralı cümleleri gönderilir.")
    with st.expander("Gönderilecek metinler ve talimat"):
        st.text(models.PROMPT)
        st.json(data)
    enabled = {}
    for name in models.URLS:
        key, model = (setting("PPK_" + name.upper() + suffix) for suffix in ("_KEY", "_MODEL"))
        if key and model:
            enabled[name] = (key, model)
    if not enabled:
        st.info("Harici modeller kapalı. Bağlantı için PPK_LAB.md dosyasındaki ayarları kullanın.")
        return
    selected = st.multiselect("Sağlayıcılar", list(enabled), key="ppk_providers")
    token = hashlib.sha256((models.PROMPT + json.dumps(data)).encode()).hexdigest()
    cache = st.session_state.setdefault("ppk_reviews", {})
    run = st.button("Seçilenlere gönder ve değerlendir", disabled=not selected)
    results = []
    for name in selected:
        key, model = enabled[name]
        index = (token, name, model)
        if run and index not in cache:
            try:
                with st.spinner(name + " değerlendiriyor"):
                    cache[index] = models.review(name, model, key, data)
            except Exception:
                st.warning(f"{name} yanıtı alınamadı veya doğrulanamadı. Model ve bağlantı ayarlarını kontrol edin.")
        if index in cache:
            results.append({"Model": name, "Sürüm": model, **cache[index]})
    if results:
        st.dataframe(pd.DataFrame(results), hide_index=True)
        tones = [r["ton"] for r in results if r["ton"] is not None]
        if len(tones) >= 2:
            st.write(f"LLM medyanı {median(tones):+.1f} · En yüksek ve en düşük puan farkı {max(tones)-min(tones)}")
            if pd.notna(communication) and abg is not None:
                combined = .75 * mean_tone(tones) + .20 * communication * 100 + .05 * abg
                if len(tones) == 3:
                    st.metric("Deneysel beş model endeksi", f"{combined:+.1f}")
                    st.caption("Her büyük dil modeli %25, deneysel RoBERTa %20, karar hariç ABG %5. Ağırlıklar doğrulanmadı.")
        st.download_button("Yorumları indir", json.dumps(results, ensure_ascii=False, indent=2),
                           "yorumlar.json", "application/json")


def thresholds(frame, details, utils):
    ann = utils.fetch_annotations()
    fit = None if ann.empty else analysis.optimize(frame, details, ann, utils.text_fingerprint)
    if fit is None:
        st.info("Eşik seçimi için yeterli eşleşme, sınıf veya ayrı toplantı yok.")
        return
    (n, margin), cutoff, scores = fit
    st.subheader("Uzman etiketleriyle eşik seçimi")
    st.write(f"Test başlangıcı {cutoff:%d.%m.%Y} · Nötr olasılığı ≥ {n:.0%} veya mutlak ton < {margin:.2f} ise ayarlı etiket nötr.")
    st.caption("İlk yaklaşık %70 ile 117 eşik çifti arasından makro F1 seçilir. Sonraki toplantılar seçimde kullanılmaz. Tekil karar dışı cümleler ilk görüldüğü tarihte sayılır. Çoğunluk gerekir, tek oy geçerlidir. Çekimser yanıtlar hata sayılır. Bu, geçmiş veride zaman sıralı bir sınamadır.")
    st.dataframe(scores.round(4), hide_index=True)
    st.download_button("Eşik karşılaştırmasını indir", scores.to_csv(index=False).encode("utf-8-sig"), "esikler.csv")
    st.caption("Ayarlı seri yalnızca karşılaştırma içindir. Seçim dönemindeki değerler geriye dönük hesaplanır. Piyasa testi ve birleşik endeks standart iletişim puanını kullanır.")


def checks(frame, details, utils):
    st.subheader("Beklenti ve piyasa tepkisi")
    template = frame[["id"]].assign(beklenti_bp="", tepki_5="", tepki_15="", tepki_30="", tepki_60="")
    st.download_button("Piyasa CSV şablonu", template.to_csv(index=False), "piyasa.csv")
    st.caption("Her id için karar öncesi beklenen değişimi baz puanla girin. İndirim negatiftir. Tek bir varlığın 5, 15, 30 ve 60 dakikalık değişimlerini aynı birimde ekleyebilirsiniz.")
    upload = st.file_uploader("Doldurulmuş piyasa verisi", type="csv", key="ppk_market")
    if upload:
        try:
            upload.seek(0)
            joined = analysis.market(frame, upload)
        except (ValueError, UnicodeError, pd.errors.ParserError):
            st.error("Şablon, kayıt numaraları ve sayısal değerleri kontrol edin.")
            return
        st.dataframe(joined, hide_index=True)
        windows = [c for c in joined if c.startswith("tepki_")]
        if windows:
            st.caption("Pearson korelasyonu, en az 3 eşleşme. Nedensellik veya öngörü başarısı ölçmez.")
            factors = ["Sürpriz (bp)", "Değişim", "Yönlendirme"]
            st.dataframe(joined[factors + windows].astype(float).corr(min_periods=3).loc[factors, windows])
            target = st.selectbox("Dönem dışı test için tepki penceresi", windows)
            errors = analysis.walk_forward(joined, target)
            if errors.empty:
                st.info("En az 12 eksiksiz geçmiş gözlem, bağımsız açıklayıcı değişkenler ve bir sonraki gözlem gerekli.")
            else:
                st.write(f"Ortalama mutlak hata · {len(errors)} toplantı")
                st.dataframe(errors.set_index("Tarih").mean().to_frame("MAE"))
                st.caption("Her toplantı için doğrusal modeller yalnızca önceki toplantılarla yeniden kurulur. Karar ve metin açıklandıktan sonraki ilişkiyi sınar.")


def render(utils):
    logs, sentences = utils.fetch_all_data(), utils.fetch_sentences(version=utils.PIPELINE_VERSION)
    if logs.empty or sentences.empty:
        st.info("Supabase bağlantısını ve Ton Haritası sekmesindeki önbelleği kontrol edin.")
        return
    logs = logs.copy()
    logs["source"] = logs.source.fillna("Kaynak belirtilmedi")
    series = logs.source.map(analysis.source_group)
    source = st.selectbox("Karar serisi", series.unique(), key="ppk_series")
    logs = logs[series == source].copy()
    logs["period_date"] = pd.to_datetime(logs.period_date, errors="coerce")
    logs = logs.dropna(subset=["period_date"]).sort_values("period_date")
    if logs.period_date.duplicated().any():
        st.warning("Aynı tarihte birden fazla kayıt var. Önce mükerrer kayıtları kontrol edin.")
        return
    frame, details = analysis.history(logs, sentences, utils.text_fingerprint)
    if len(details) < len(logs):
        st.warning(f"{len(logs)-len(details)} kayıt eksik, geçersiz veya güncel değil. Ton Haritası önbelleğini kontrol edin.")
    if not details:
        return
    st.caption(f"{len(details)} karar · {logs.source.nunique()} kaynak adı · {frame['Karar (bp)'].notna().sum()} politika faizi değişimi okundu. Ara kararlar tarih sırasına dahildir.")
    if st.checkbox("Uzman etiketleriyle karşılaştır", value=True):
        try:
            thresholds(frame, details, utils)
        except Exception as exc:
            st.warning(f"Etiket karşılaştırması çalışmadı ({type(exc).__name__}). Temel seri kullanılabilir.")
    labels = {r.id: f"{r.Tarih:%Y-%m-%d} · #{r.id}" for r in frame.itertuples()}
    current = st.selectbox("Karar tarihi", list(details)[::-1], format_func=labels.get, key="ppk_date")
    pos = frame.index[frame.id == current][0]
    doc = frame.iloc[pos]
    after = details[current]
    before = details.get(frame.id.iloc[pos-1], []) if pos else []
    for col, name in zip(st.columns(5), ["Karar (bp)", "Ham", "Karar hariç ham", "İletişim", "Değişim"]):
        value = doc[name]
        col.metric(name, "—" if pd.isna(value) else f"{value:+.0f}" if name == "Karar (bp)" else f"{value:+.3f}")
    st.caption(f"İletişim hesabına {int(doc.Kapsam)}/{int(doc.Toplam)} cümle girdi. Değişim bir önceki kayda göre hesaplandı.")
    with st.expander("Yöntem ve sınırlamalar"):
        st.write("Ham ton tüm cümlelerin P(şahin) − P(güvercin) ortalamasıdır. Karar hariç ham yalnızca tespit edilen faiz kararlarını çıkarır. İletişim ayrıca koşullu makroihtiyati tedbirleri ve belirsiz cümleleri dışarıda bırakır. Nötr olasılığı en az %60 ise katkı sıfırdır. Diğer cümlelerde nötr en yüksekse veya mutlak fark 0,20 altındaysa sonuç belirsizdir.")
        st.write("Karar ve yönlendirme sözcük kalıplarıyla belirlenir. İngilizce PPK metinleri için tasarlandı. Yönlendirme yalnızca bu gruptaki katkıların ortalamasıdır. Eşikler deneysel, boş değerler hesaplanamayan sonuçlardır.")
    table = frame.set_index("Tarih")
    cols = ["Ham", "İletişim", "Yönlendirme"]
    if "Ayarlı" in frame:
        cols.append("Ayarlı")
        st.caption(f"Ayarlı iletişim {doc['Ayarlı']:+.3f}" if pd.notna(doc["Ayarlı"]) else "Ayarlı iletişim hesaplanamadı.")
    st.line_chart(table[cols].astype(float))
    st.bar_chart(table[["Değişim"]].astype(float))
    st.download_button("Tarihsel skorları indir", frame.to_csv(index=False).encode("utf-8-sig"), "ppk.csv")
    st.dataframe(pd.DataFrame(after), hide_index=True)
    if before:
        comparison = pd.DataFrame(analysis.changes(before, after))
        st.subheader(f"Metin değişiklikleri · {labels[frame.id.iloc[pos-1]]} ile karşılaştırma")
        st.caption("Sözcük ve karakter benzerliğine dayalı yaklaşık eşleşme. Anlam değişikliklerini ayrıca kontrol edin.")
        if not st.checkbox("Korunan cümleleri göster"):
            comparison = comparison[comparison.Durum != "Korundu"]
        st.dataframe(comparison, hide_index=True)
    else:
        st.info("Önceki kayıt yok veya cümleleri eksik.")
    checks(frame, details, utils)
    body = " ".join(r["Cümle"] for r in after if r["Tür"] != "Karar")
    abg = None
    if body:
        result = utils.calculate_abg_scores(pd.DataFrame([{"text_content": body}])).iloc[0]
        if result.n_match >= 6:
            abg = 100 * (result.abg_index - 1)
            st.caption(f"Karar hariç ABG {abg:+.1f} / 100 · {result.n_match} eşleşme")
        else:
            st.caption("Karar hariç ABG için 6 eşleşme bulunamadı.")
    reviewers(before, after, doc["İletişim"], abg)
