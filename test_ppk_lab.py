import io
import json
import unittest
from unittest.mock import patch

import pandas as pd

import ppk_analysis as a
import ppk_models as m


def sample():
    logs = pd.DataFrame([dict(id=i, period_date=pd.Timestamp(2025, i, 1), source="TCMB",
                              text_content=str(i)) for i in (1, 2, 3)])
    sentences = []
    for d in logs.itertuples():
        for idx, (text, h, v) in enumerate([
            ("The Committee has decided to reduce the policy rate from 39.5 percent to 38 percent.", 0, .998),
            ("The Committee has also lowered the overnight lending rate.", 0, .997),
            ("The monetary policy stance will be tightened.", .998, 0),
            ("In case of unexpected developments additional macroprudential measures may be used.", 0, .996),
            ("Outlook.", .109, 0),
        ]):
            sentences.append(dict(log_id=d.id, period_date=d.period_date, sent_idx=idx, sent_total=5,
                                  text_hash=str(d.id), sentence=text, hawk=h, dove=v, neut=1-h-v, diff=h-v))
    return logs, pd.DataFrame(sentences)


class TestLab(unittest.TestCase):
    def test_source(self):
        for s in ("TCMB", "TCMB PPK Kararı", "TCMB PPK", "TCMB PPK Ara Kararı", " TCMB  PPK KARARI "):
            self.assertEqual(a.source_group(s), "TCMB PPK")
        self.assertEqual(a.source_group("TCMB Sunumu"), "TCMB Sunumu")

    def test_bullets_and_corridor(self):
        intro = "The Monetary Policy Committee (MPC) has decided to: ."
        item = "- increase the policy rate (one-week repo auction rate) from 10.25 percent to 15 percent, and."
        self.assertEqual(a.basis_points(a.decision_text(item, intro)), 475)
        self.assertIsNone(a.basis_points(a.decision_text(item, "A possible future action:")))
        overnight = "Accordingly, the Committee has decided to raise the Central Bank overnight lending rate to 46 percent."
        unchanged = "The policy rate (the one-week repo auction rate), and the Central Bank overnight borrowing rate were kept at 42.5 percent and 41 percent, respectively.."
        self.assertIsNone(a.basis_points(overnight))
        self.assertEqual(a.basis_points(unchanged), 0)
        _, sentences = sample()
        g = sentences.iloc[:3].copy()
        for first, second, expected in [(intro,item,475),(overnight,unchanged,0)]:
            g["sentence"] = [first, second, "Inflation risks persist."]
            rows, stats = a.analyze(g)
            self.assertEqual(stats["Karar (bp)"], expected)
            self.assertEqual(rows[1]["Yeni"], "Hariç")

    def test_threshold_split(self):
        logs, sentences = sample()
        frame, details = a.history(logs, sentences, str)
        votes = []
        for i in range(30):
            doc = 1 if i < 20 else 2
            details[doc].append(dict(details[doc][-1], **{"Cümle":str(i), "Ham":(i%3-1)*.7}))
            votes.append(dict(sentence_hash=str(i), annotator="test", label=["DOVE","NEUT","HAWK"][i%3]))
        details[3].append(details[1][-1].copy())
        ann = pd.DataFrame(votes)
        best, cutoff, scores = a.optimize(frame, details, ann, str)
        self.assertEqual(cutoff, logs.iloc[1].period_date)
        self.assertEqual(scores.N.tolist(), [20]*3+[10]*3+[30]*3)
        ann.loc[20:, "label"] = "HAWK"
        self.assertEqual(a.optimize(frame, details, ann, str)[0], best)

    def test_scores(self):
        logs, sentences = sample()
        copy = sentences.copy()
        frame, details = a.history(logs, sentences, str)
        pd.testing.assert_frame_equal(copy, sentences)
        self.assertAlmostEqual(frame.loc[0, "İletişim"], .499)
        self.assertAlmostEqual(frame.loc[0, "Karar hariç ham"], (.998-.996+.109)/3)
        self.assertAlmostEqual(frame.loc[0, "Yönlendirme"], .998)
        self.assertEqual(frame.loc[0, "Karar (bp)"], -150)
        self.assertEqual([r["Yeni"] for r in details[1]], ["Hariç","Hariç","Şahin","İncele","Nötr"])
        self.assertEqual(details[1][-1]["Eski"], "Şahin")
        self.assertEqual(a.classify(.44,.25,.31,"Diğer")[0], "Belirsiz")

    def test_action(self):
        self.assertEqual(a.basis_points("The Committee has decided to keep the policy rate at 36 percent."), 0)
        self.assertEqual(a.basis_points("Kurul politika faizinin yüzde 39,5’ten yüzde 38’e indirilmesine karar vermiştir."), -150)
        self.assertIsNone(a.basis_points("The Committee will determine the policy rate."))
        self.assertEqual(a.role("The Committee will determine the policy rate."), "Yönlendirme")

    def test_gaps(self):
        logs, s = sample()
        for key, bad in [("text_hash", "stale"), ("hawk", 1.2), ("sent_total", 10)]:
            changed = s.copy()
            changed.loc[5, key] = bad
            frame, details = a.history(logs, changed, str)
            self.assertNotIn(2, details)
            self.assertTrue(frame["Değişim"].isna().all())

    def test_diff(self):
        def rows(*texts):
            return [{"Cümle": x} for x in texts]
        result = a.changes(rows("Price level rose.", "Held", "Held"), rows("held", "Price level fell.", "ABC"))
        self.assertEqual([r["Durum"] for r in result], ["Korundu", "Değişti", "Eklendi", "Çıkarıldı"])

    def test_csv(self):
        frame, _ = a.history(*sample(), str)
        result = a.market(frame, io.StringIO("id,beklenti_bp\n1,-250\n"))
        self.assertEqual(result.loc[0, "Sürpriz (bp)"], 100)
        self.assertTrue(pd.isna(result.loc[1, "Sürpriz (bp)"]))
        with self.assertRaises(ValueError):
            a.market(frame, io.StringIO("id,beklenti_bp\n1,-250\n1,0\n"))

    def test_votes(self):
        _, details = a.history(*sample(), str)
        ann = pd.DataFrame([dict(sentence_hash="Outlook.", annotator="one", label="NEUT")])
        old, new = a.validation(details, ann, str)
        self.assertEqual(old["Doğru / tüm eşleşen"], 0)
        self.assertEqual(new["Doğru / tüm eşleşen"], 1)

    def test_walk_forward(self):
        frame = pd.DataFrame([{"Tarih":i, "Sürpriz (bp)":i, "Değişim":i%3,
                               "Yönlendirme":i%5, "tepki_5":i+2*(i%3)} for i in range(16)])
        errors = a.walk_forward(frame, "tepki_5")
        self.assertEqual(len(errors), 4)
        self.assertLess(errors["Sürpriz + iletişim"].max(), 1e-9)
        frame.loc[15, "tepki_5"] = 500
        pd.testing.assert_frame_equal(errors.iloc[:-1], a.walk_forward(frame, "tepki_5").iloc[:-1])

    @patch("ppk_models.requests.post")
    def test_api(self, post):
        doc = {"onceki": {}, "guncel": {1:"Text"}}
        for name in m.URLS:
            for i in (1, 99):
                raw = json.dumps(dict(ton=25, yonlendirme=None, degisim=None, kanit=[i], gerekce="ok"))
                post.return_value.json.return_value = {"content":[{"text":raw}], "choices":[{"message":{"content":raw}}]}
                if i == 1:
                    self.assertEqual(m.review(name, "example", "fake", doc)["ton"], 25)
                else:
                    with self.assertRaises(ValueError):
                        m.review(name, "example", "fake", doc)

    def test_ui(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_string("""
from types import SimpleNamespace
from test_ppk_lab import sample
import pandas as pd
import ppk_lab
ppk_lab.setting = lambda name: None
logs, sentences = sample()
ppk_lab.render(SimpleNamespace(fetch_all_data=lambda: logs, PIPELINE_VERSION="v2",
    fetch_sentences=lambda version: sentences, text_fingerprint=str, fetch_annotations=pd.DataFrame,
    calculate_abg_scores=lambda x: pd.DataFrame([dict(abg_index=1.,n_match=7)])))
""").run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "-150")
        app.selectbox[1].select(1).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[-1].value, "—")


if __name__ == "__main__":
    unittest.main()
