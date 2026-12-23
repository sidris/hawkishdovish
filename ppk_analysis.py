"""Read-only experimental scoring. No Streamlit, network or database calls."""
import re
from difflib import SequenceMatcher
from statistics import mean

import numpy as np
import pandas as pd

RATE = r"(?:policy rate|one.week repo|repo auction rate|overnight (?:lending|borrowing)|borrowing rate|lending rate|interest rates?)"
VERB = r"(?:keep|kept|maintain(?:ed)?|hold|held|leave|left|raise[ds]?|increase[ds]?|cut|reduce[ds]?|lower(?:ed)?|decrease[ds]?|hike[ds]?)"
GUIDE = r"\b(?:will|would|may|might|could|shall|if|in case|until|going forward|meeting.by.meeting)\b|sürdürülecek|halinde|belirlenecek"
PRUDENTIAL = r"macro.?prudential|makroihtiyati"


def normalize(text):
    return " ".join(text.lower().replace("i̇", "i").split()).strip(" .")


def source_group(name):
    key = normalize(name).replace("ı", "i")
    if key in {"tcmb", "tcmb ppk", "tcmb ppk karari", "tcmb ppk ara karari"}:
        return "TCMB PPK"
    return name


def decision_text(text, previous=""):
    """Rejoin a split decision lead-in only for an immediately following action."""
    head = normalize(previous).rstrip(" :")
    action = re.sub(r"^(?:[-•–—*]|\(?\d+[.)])\s*", "", normalize(text))
    if (re.search(r"\bdecided to$", head) and re.match(VERB + r"\b", action)
            and re.search(RATE, action)):
        return head + " " + action
    return normalize(text)


def role(text):
    s = normalize(text)
    if re.search(PRUDENTIAL, s) and re.search(r"in case|\bif\b|halinde", s):
        return "Koşullu tedbir"
    if re.search(RATE, s) and (
        re.search(r"\bdecided to (?:also )?" + VERB + r"\b", s)
        or re.search(r"\b(?:committee|bank|mpc|board) (?:has )?(?:also )?" + VERB + r"\b", s)
        or re.search(r"\b(?:was|were|has been|have been) (?:kept|maintained|raised|lowered|reduced|increased|left unchanged)\b", s)
    ):
        return "Karar"
    if re.search(r"politika faiz|gecelik.*borç|repo ihale", s) and re.search(
        r"karar ver|sabit tutmuştur|indirmiştir|yükseltmiştir|artırmıştır", s
    ):
        return "Karar"
    if re.search(GUIDE, s) and re.search(
        r"monetary policy|policy rate|tighten|easing|step size|policy decisions|para politika|politika faiz|sıkılaş", s
    ):
        return "Yönlendirme"
    return "Diğer"


def basis_points(text):
    s = normalize(text)
    if role(s) != "Karar" or not re.search(r"policy rate|repo auction|politika faiz|repo ihale", s):
        return None
    policy = re.search(r"policy rate|repo auction|politika faiz|repo ihale", s)
    # A shared passive predicate may follow both the policy and overnight rates.
    if re.search(r"\b(?:were|have been) (?:kept|maintained|left unchanged)\b", s[policy.end():]):
        return 0
    s = re.split(r"overnight|gecelik", s)[0]
    if not re.search(r"policy rate|repo auction|politika faiz|repo ihale", s):
        return None
    if re.search(r"\b(?:keep|kept|hold|held|unchanged|maintained|maintain)\b|sabit tut", s):
        return 0
    pair = re.search(r"from\s+([\d.]+)\s*(?:percent|%)\s+to\s+([\d.]+)\s*(?:percent|%)", s)
    if not pair:
        pair = re.search(r"yüzde\s+([\d,]+)['’]\w+\s+yüzde\s+([\d,]+)", s)
    if pair:
        start, end = (float(v.replace(",", ".")) for v in pair.groups())
        return round((end - start) * 100, 2)
    return None


def classify(h, d, n, kind):
    if kind == "Karar":
        return "Hariç", None
    if kind == "Koşullu tedbir":
        return "İncele", None
    if n >= .60:
        return "Nötr", 0.
    if n >= max(h, d) or abs(h - d) < .20:
        return "Belirsiz", None
    return ("Şahin" if h > d else "Güvercin"), h - d


def average(values):
    valid = [x for x in values if x is not None]
    return mean(valid) if valid else None


def analyze(group):
    rows = []
    previous = ""
    decisions = []
    for r in group.sort_values("sent_idx").itertuples():
        s = decision_text(r.sentence, previous)
        previous = r.sentence
        kind = role(s)
        if kind == "Karar":
            bp = basis_points(s)
            if bp is not None:
                decisions.append(bp)
        label, score = classify(r.hawk, r.dove, r.neut, kind)
        old = "Şahin" if r.diff >= .1 else "Güvercin" if r.diff <= -.1 else "Nötr"
        rows.append({"No": int(r.sent_idx)+1, "Cümle": r.sentence, "Tür": kind,
                     "Eski": old, "Yeni": label, "Ham": r.diff, "Katkı": score,
                     "P(nötr)": r.neut})
    return rows, {
        "Ham": mean(r["Ham"] for r in rows),
        "Karar hariç ham": average(r["Ham"] for r in rows if r["Tür"] != "Karar"),
        "İletişim": average(r["Katkı"] for r in rows),
        "Yönlendirme": average(r["Katkı"] for r in rows if r["Tür"] == "Yönlendirme"),
        "Karar (bp)": decisions[0] if len(set(decisions)) == 1 else None,
        "Kapsam": sum(r["Katkı"] is not None for r in rows),
        "Toplam": len(rows),
    }


def history(logs, sentences, fingerprint):
    groups = {str(key): g for key, g in sentences.groupby("log_id")}
    details, metrics = {}, []
    for doc in logs.sort_values("period_date").itertuples():
        g = groups.get(str(doc.id))
        dt = pd.Timestamp(doc.period_date)
        item = {"id": doc.id, "Tarih": dt, "Özgün kaynak": doc.source}
        metrics.append(item)
        if g is None:
            continue
        g = g[g.text_hash.eq(fingerprint(doc.text_content)) & g.period_date.eq(dt)]
        if g.empty or sorted(g.sent_idx.dropna()) != list(range(len(g))) or not g.sent_total.eq(len(g)).fillna(False).all():
            continue
        probs = g[["hawk", "dove", "neut"]].to_numpy(dtype=float)
        if not (np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all()
                and np.allclose(probs.sum(axis=1), 1, atol=.005)
                and np.allclose(probs[:, 0]-probs[:, 1], g["diff"], atol=.005)):
            continue
        details[doc.id], scores = analyze(g)
        item.update(scores)
    frame = pd.DataFrame(metrics)
    if details:
        frame["Değişim"] = frame["İletişim"].astype(float).diff()
    return frame, details


def changes(before, after):
    """One-to-one lexical alignment with exact matches reserved first."""
    a, b = [[normalize(r["Cümle"]) for r in rows] for rows in (before, after)]
    pairs, used = {}, set()
    for j, new in enumerate(b):
        for i, old in enumerate(a):
            if i not in used and new == old:
                pairs[j] = (i, "Korundu")
                used.add(i)
                break
    candidates = [(SequenceMatcher(None, old, new, autojunk=False).ratio(), i, j)
                  for i, old in enumerate(a) if i not in used
                  for j, new in enumerate(b) if j not in pairs]
    for ratio, i, j in sorted(candidates, reverse=True):
        if ratio >= .60 and i not in used and j not in pairs:
            pairs[j] = (i, "Değişti")
            used.add(i)
    out = []
    for j, row in enumerate(after):
        i, state = pairs.get(j, (None, "Eklendi"))
        out.append({"Durum": state, "Önceki": before[i]["Cümle"] if i is not None else "",
                    "Güncel": row["Cümle"]})
    return out + [{"Durum": "Çıkarıldı", "Önceki": r["Cümle"], "Güncel": ""}
                  for i, r in enumerate(before) if i not in used]


def examples(details, annotations, fingerprint):
    labels = {"HAWK": "Şahin", "DOVE": "Güvercin", "NEUT": "Nötr"}
    votes = {}
    for key, group in annotations.groupby("sentence_hash"):
        counts = group.drop_duplicates("annotator").label.value_counts()
        if counts.iloc[0] > counts.sum()/2 and counts.index[0] in labels:
            votes[key] = labels[counts.index[0]]
    # Keep a repeated sentence in its first meeting only, before splitting.
    unique = {}
    for doc_id, rows in details.items():
        for r in rows:
            key = fingerprint(r["Cümle"])
            if key in votes and r["Tür"] != "Karar":
                unique.setdefault(key, (votes[key], r, doc_id))
    return list(unique.values())


def validation(details, annotations, fingerprint):
    from sklearn.metrics import f1_score
    labels = {"HAWK": "Şahin", "DOVE": "Güvercin", "NEUT": "Nötr"}
    matched = [(v, r) for v, r, _ in examples(details, annotations, fingerprint)]
    result = []
    for method in ("Eski", "Yeni"):
        active = [(v, r[method]) for v, r in matched if r[method] in labels.values()]
        result.append({"Yöntem": method, "Eşleşen": len(matched), "Puanlanan": len(active),
                       "Macro F1 (puanlanan)": f1_score(*zip(*active), labels=list(labels.values()),
                                                        average="macro", zero_division=0) if active else None,
                       "Doğru / tüm eşleşen": sum(v == p for v, p in active)/len(matched) if matched else None})
    return result


def predict(row, params):
    if row["Tür"] in ("Karar", "Koşullu tedbir"):
        return row["Yeni"], None
    neutral, margin = params
    diff = row["Ham"]
    if row["P(nötr)"] >= neutral or abs(diff) < margin:
        return "Nötr", 0.
    return ("Şahin" if diff > 0 else "Güvercin"), diff


def quality(samples, rule):
    # Abstentions are false negatives. A method cannot win by ignoring hard rows.
    pairs = [(label, rule(row)) for label, row, _ in samples]
    f1 = []
    for label in ("Şahin", "Nötr", "Güvercin"):
        hits = sum(a == b == label for a, b in pairs)
        denom = sum((a == label) + (b == label) for a, b in pairs)
        f1.append(2 * hits / denom if denom else 0.)
    correct = sum(a == b for a, b in pairs)
    return {"N": len(pairs), "Doğru": correct, "Doğruluk": correct / len(pairs),
            "Makro F1": mean(f1), "Çekimser": sum(b in ("İncele", "Belirsiz") for _, b in pairs)}


def optimize(frame, details, annotations, fingerprint):
    samples = examples(details, annotations, fingerprint)
    if len(samples) < 20:
        return None
    dates = frame.set_index("id")["Tarih"].to_dict()
    samples.sort(key=lambda x: dates[x[2]])
    cutoff = dates[samples[int(.70 * len(samples))][2]]
    train = [s for s in samples if dates[s[2]] < cutoff]
    test = [s for s in samples if dates[s[2]] >= cutoff]
    if len(train) < 12 or len(test) < 5 or len({s[0] for s in train}) < 3:
        return None
    def objective(params):
        stats = quality(train, lambda r: predict(r, params)[0])
        return stats["Makro F1"], stats["Doğruluk"], -abs(params[0]-.6), -abs(params[1]-.2)
    grid = [(n, m) for n in (.4, .5, .6, .7, .8, .9, .95, .99, 1.)
            for m in (.05, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99)]
    best = max(grid, key=objective)
    rules = {"Ana": lambda r: r["Eski"], "Laboratuvar": lambda r: r["Yeni"],
             "Ayarlı": lambda r: predict(r, best)[0]}
    results = [{"Dönem": split, "Yöntem": method, **quality(part, rule)}
               for split, part in [("Seçim", train), ("Test", test), ("Tümü", samples)]
               for method, rule in rules.items()]
    adjusted = {}
    for doc_id, rows in details.items():
        contributions = []
        for row in rows:
            row["Ayarlı"], value = predict(row, best)
            contributions.append(value)
        adjusted[doc_id] = average(contributions)
    frame["Ayarlı"] = frame.id.map(adjusted).astype(float)
    frame["Ayarlı değişim"] = frame["Ayarlı"].diff()
    return best, cutoff, pd.DataFrame(results)


def market(frame, csv):
    data = pd.read_csv(csv)
    cols = ["id", "beklenti_bp", "tepki_5", "tepki_15", "tepki_30", "tepki_60"]
    if not set(cols[:2]).issubset(data):
        raise ValueError("id ve beklenti_bp gerekli")
    data = data[[c for c in cols if c in data]].apply(pd.to_numeric, errors="raise")
    if not data.id.isin(frame.id).all() or np.isinf(data.to_numpy(dtype=float)).any():
        raise ValueError("Geçersiz kayıt")
    joined = frame.merge(data, on="id", how="left", validate="one_to_one")
    joined["Sürpriz (bp)"] = joined["Karar (bp)"] - joined.beklenti_bp
    return joined


def walk_forward(data, target, minimum=12):
    """Compare surprise only vs surprise + language, with identical samples."""
    factors = ["Sürpriz (bp)", "Değişim", "Yönlendirme"]
    table = data.sort_values("Tarih").dropna(subset=factors + [target])
    y = table[target].to_numpy(dtype=float)
    design = np.column_stack((np.ones(len(table)), table[factors].to_numpy(dtype=float)))
    errors = []
    for i in range(minimum, len(y)):
        if np.linalg.matrix_rank(design[:i]) < design.shape[1]:
            continue
        item = {"Tarih": table.iloc[i].Tarih}
        for width, name in [(2, "Sürpriz"), (4, "Sürpriz + iletişim")]:
            weights = np.linalg.lstsq(design[:i, :width], y[:i], rcond=None)[0]
            item[name] = abs(y[i] - design[i, :width] @ weights)
        errors.append(item)
    return pd.DataFrame(errors)
