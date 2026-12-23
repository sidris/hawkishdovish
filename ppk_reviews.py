"""Streamlit controls for the test branch only."""
import json
from statistics import mean, median

import pandas as pd
import streamlit as st

from ppk_cost import Ledger, Job, RATES, run_batch
import ppk_models as models


def usd(amount):
    return f"${amount/1_000_000:.5f}"


def load_config(setting):
    keys, versions = {}, {}
    defaults = {"OpenAI":"gpt-5.4-mini", "Claude":"claude-haiku-4-5-20251001",
                "Gemini":"gemini-3.1-flash-lite"}
    for name in models.URLS:
        prefix = "PPK_" + name.upper()
        model = setting(prefix + "_MODEL") or defaults[name]
        if model:
            versions[name] = model
            if setting(prefix + "_KEY") and (name, model) in RATES:
                keys[name] = setting(prefix + "_KEY")
    return keys, versions


def build_jobs(frame, details, versions):
    jobs = []
    ids = frame.id.tolist()
    for i, (ident, day) in enumerate(zip(ids, frame.Tarih)):
        if ident not in details or (i and ids[i-1] not in details):
            continue
        data = models.payload(details[ids[i-1]] if i else [], details[ident])
        for provider, model in versions.items():
            jobs.append(Job(day.strftime("%Y-%m-%d"), provider, model, data))
    return jobs


def report(jobs, saved, date, communication, abg):
    history, selected = [], []
    for job in jobs:
        row = saved.get(job.fingerprint)
        if not row or row["status"] != "done":
            continue
        result = row["result"]
        history.append({"Tarih": job.meeting, "Model": job.provider, "Ton": result["ton"]})
        if job.meeting == date:
            selected.append({"Model": job.provider, "Sürüm": job.model, **result})
    if not history:
        st.info("Henüz bu metin ve model sürümleriyle kaydedilmiş sonuç yok.")
        return
    if selected:
        tones = [r["ton"] for r in selected if r["ton"] is not None]
        if tones:
            center = median(tones)
            band = "şahin" if center >= 10 else "güvercin" if center <= -10 else "nötr"
            st.write(f"{date} kararında {len(tones)} modelin ortanca tonu {center:+.1f} ({band}).")
            if len(tones) >= 2:
                st.write(f"En yüksek ve en düşük puan arasında {max(tones)-min(tones)} puan fark var.")
            if len(tones) == 3 and pd.notna(communication) and abg is not None:
                st.metric("Deneysel beş model endeksi",
                          f"{.75*mean(tones)+20*communication+.05*abg:+.1f}")
                st.caption("Her dil modeli %25, iletişim %20, karar hariç ABG %5.")
        moves = [r["degisim"] for r in selected if r["degisim"] is not None]
        if moves:
            shift = median(moves)
            st.write(f"Önceki karara göre ortanca değişim {shift:+.1f}. "
                     + ("Modeller değişimin yönünde ayrışıyor." if min(moves)<0<max(moves)
                        else "Değişimde zıt yönlü görüş yok."))
        for r in selected:
            with st.expander(r["Model"] + " · " + r["Sürüm"], expanded=True):
                st.text(f"Ton {r['ton']}  |  Yönlendirme {r['yonlendirme']}  |  Değişim {r['degisim']}")
                st.text(r["gerekce"])
                st.caption("Dayanak cümleler " + ", ".join(map(str, r["kanit"])))
    else:
        st.caption("Bu tarih için kayıt yok. Aşağıda diğer tarihler gösteriliyor.")
    matrix = pd.DataFrame(history).pivot(index="Tarih", columns="Model", values="Ton").astype(float)
    matrix.index = pd.to_datetime(matrix.index)
    matrix.columns.name = None
    st.subheader("Model bazında tarihsel ton")
    st.line_chart(matrix)
    gaps = (matrix.max(axis=1)-matrix.min(axis=1)).where(matrix.count(axis=1) >= 2)
    if gaps.notna().any():
        st.subheader("Görüş ayrılığı · en yüksek ve en düşük puan farkı")
        st.bar_chart(gaps.rename("Puan farkı").to_frame())
    st.dataframe(matrix.assign(Fark=gaps).sort_index(ascending=False))


def show(frame, details, current, abg, client, setting):
    st.subheader("Yapay zekâ analizleri ve bütçe")
    keys, versions = load_config(setting)
    if not client:
        st.warning("Veritabanı bağlı değil. Ücretli işlemler kapalı.")
        return
    ledger = Ledger(client, setting("PPK_LEDGER_TOKEN"))
    try:
        state = ledger.call("read")
    except Exception:
        st.error("Kalıcı kayıt servisine erişilemiyor. Ücretli işlemler kapalı. PPK_LAB.md kurulumuna bakın.")
        return
    if state["state"] != "ok":
        st.warning("Kayıt erişimi kapalı. Test uygulamasının Secrets ayarına PPK_LEDGER_TOKEN ekleyin.")
        return
    records = state["rows"]
    saved = {r["fingerprint"]: r for r in records}
    month = pd.Timestamp.now(tz="UTC").strftime("%Y-%m")
    metered = sum(r["cost"] or 0 for r in records if pd.Timestamp(r["created_at"]).tz_convert("UTC").strftime("%Y-%m") == month)
    left = max(0, state["limit"] - state["spent"])
    st.caption(f"{month} UTC · Aylık sınır {usd(state['limit'])} · Yalnızca laboratuvar çağrıları")
    for col, label, amount in zip(st.columns(3), ["Kullanım tahmini","Ayrılan bütçe","Kalan bütçe"],
                                  [metered, max(0,state["spent"]-metered),left]):
        col.metric(label, usd(amount))
    st.caption("Token sayıları sağlayıcıdan gelir. Standart metin tarifesiyle hesaplanan tutar tahminidir. Ücretsiz kota, indirim ve vergiler dahil değildir. Sağlayıcı faturası farklı olabilir.")
    if records:
        with st.expander(f"Kalıcı arşiv ve harcama dökümü · {len(records)} istek"):
            usage = [{"Tarih":r["meeting"],"Sağlayıcı":r["provider"],"Model":r["model"],
                      "Durum":r["status"],"Giriş":(r["usage_data"] or {}).get("input"),
                      "Çıkış":(r["usage_data"] or {}).get("output"),
                      "Tahmin USD":r["cost"]/1e6 if r["cost"] is not None else None,
                      "Ayrılan USD":r["reserved"]/1e6 if r["cost"] is None else 0,
                      "Zaman":r["created_at"]} for r in records]
            st.dataframe(pd.DataFrame(usage), hide_index=True)
            st.download_button("Tüm sürümleri ve gerekçeleri indir", json.dumps(records,ensure_ascii=False,indent=2),
                               "ppk-arsiv.json","application/json")
            st.download_button("Kullanım dökümünü indir", pd.DataFrame(usage).to_csv(index=False).encode("utf-8-sig"),
                               "ppk-harcama.csv")
    jobs = build_jobs(frame, details, versions)
    doc = frame.loc[frame.id == current].iloc[0]
    date = doc.Tarih.strftime("%Y-%m-%d")
    report(jobs, saved, date, doc["İletişim"], abg)
    st.subheader("Yeni analiz · yönetici")
    for name in models.URLS:
        if name not in keys:
            st.caption(name + (" · model tarifesi tanımsız" if name in versions and
                       (name, versions[name]) not in RATES else " · anahtar veya model eksik"))
    if not keys:
        st.info("Etkin sağlayıcı yok. PPK_LAB.md dosyasındaki Secrets ayarlarını kontrol edin.")
        return
    scope = st.radio("Kapsam", ["Seçili toplantı", "Son üç toplantı", "Tüm toplantılar"], horizontal=True)
    days = frame.Tarih.dt.strftime("%Y-%m-%d").tolist()
    targets = [date] if scope == "Seçili toplantı" else days[-3:] if scope == "Son üç toplantı" else days
    selected = st.multiselect("Sağlayıcılar", list(keys), default=list(keys),
                              format_func=lambda p: p+" · "+versions[p])
    plan = [j for j in jobs if j.meeting in targets and j.provider in selected]
    todo = list({j.fingerprint:j for j in plan if j.fingerprint not in saved}.values())
    failed = [j for j in plan if j.fingerprint in saved and saved[j.fingerprint]["status"] != "done"]
    missing = len(targets)*len(selected)-len(plan)
    st.write(f"{len(targets)} toplantı · {len(todo)} yeni istek · {sum(j.fingerprint in saved for j in plan)-len(failed)} kayıtlı sonuç · {missing} eksik metin")
    if failed:
        st.warning(f"{len(failed)} bekleyen veya doğrulanamayan istek yeniden gönderilmeyecek. Arşivi kontrol edin.")
    if not todo:
        return
    reserve = sum(j.reserved for j in todo)
    st.write(f"Tüm yeni istekler için ihtiyatlı bütçe hesabı {usd(reserve)}.")
    with st.expander("Gönderilecek metinler ve talimat"):
        st.text(models.PROMPT)
        st.json({j.meeting:j.data for j in todo}, expanded=False)
    st.caption("Güncel ve varsa önceki karar, yalnızca seçilen sağlayıcılara iletilir. Her sonuç ayrı kaydedilir. Kesilirse aynı kapsamı tekrar seçerek eksiklerden devam edin.")
    with st.form("ppk_paid_run", clear_on_submit=True):
        allowance = st.number_input("Bu işlem için üst sınır (USD)", min_value=0., max_value=1000.,
                                    value=0.10, step=.05, format="%.2f")
        pwd = st.text_input("Yönetici parolası", type="password")
        confirm = st.checkbox("Seçilen metinlerin gönderilmesini ve bu bütçeyle ücretli analizi onaylıyorum.")
        start = st.form_submit_button("Eksik analizleri başlat")
    if not start:
        return
    cap = min(round(allowance*1e6), left)
    if not confirm or cap < todo[0].reserved:
        st.warning("Onay eksik veya bütçe ilk istek için yetersiz. İstek yapılmadı.")
        return
    auth = setting("auth") or {}
    admin = auth.get("ADMIN_PWD") or setting("ADMIN_PWD")
    password = auth.get("APP_PWD") or setting("APP_PWD")
    bar = st.progress(0.)
    def progress(i, job):
        bar.progress(i/len(todo), text=f"{i+1}/{len(todo)} · {job.meeting} · {job.provider}")
    try:
        outcome, count = run_batch(ledger, todo, keys, cap, (pwd, admin, password), progress)
    except Exception:
        st.error("Kalıcı kayıt bağlantısı kesildi. İşlem durdu. Yeniden başlatmadan önce arşivi kontrol edin.")
        return
    if outcome == "admin":
        st.error("Yönetici doğrulanamadı. Yönetici ve giriş parolaları farklı olmalıdır.")
        return
    st.session_state["ppk_notice"] = (outcome, count)
    st.rerun()
