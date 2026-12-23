import unittest
from unittest.mock import patch

import ppk_cost as c
from ppk_reviews import load_config


class Fake:
    def __init__(self):
        self.rows = {}

    def call(self, op, **args):
        fid = args['fingerprint']
        if op == "reserve":
            if fid in self.rows:
                return {"state":"duplicate"}
            self.rows[fid] = args
            return {"state":"reserved", "ticket":"test"}
        self.rows[fid].update(args)
        return {"state":"saved"}


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.db = Fake()
        self.job = c.Job("2026-01-01","OpenAI","gpt-5.4-mini", {"guncel":{1:"Hello"}, "onceki":{}})
        self.auth = ("demo","demo","other")
        self.keys = {"OpenAI":"dummy"}

    def run_jobs(self, **args):
        return c.run_batch(self.db, [self.job], self.keys, args.get("cap", 50000),
                           args.get("auth", self.auth), lambda *a: None)

    @patch("ppk_models.requests.post")
    def test_denied(self, post):
        for auth in [("x","demo","other"), ("demo","demo","demo"), ("",None,None)]:
            self.assertEqual(self.run_jobs(auth=auth)[0], "admin")
        self.assertEqual(self.run_jobs(cap=1)[0],"budget")
        self.db.call = lambda *a, **kw: {"state":"budget"}
        self.assertEqual(self.run_jobs()[0],"budget")
        post.assert_not_called()

    @patch("ppk_models.requests.post")
    def test_reuse(self, post):
        post.return_value.json.return_value = {
            "usage":{"prompt_tokens":2000,"completion_tokens":400},
            "choices":[{"message":{"content":'{"ton":1,"degisim":null,"yonlendirme":4,"gerekce":"demo","kanit":[1]}'}}]}
        self.assertEqual(self.run_jobs(),("done",1))
        self.assertEqual(self.run_jobs(),("done",0))
        self.assertEqual(self.db.rows[self.job.fingerprint]["cost"],3300)
        self.assertEqual(post.call_args.kwargs["json"]["max_completion_tokens"],1024)
        post.assert_called_once()

    @patch("ppk_models.requests.post", side_effect=TimeoutError)
    def test_uncertain(self, post):
        self.assertEqual(self.run_jobs(),("check",0))
        self.assertIsNone(self.db.rows[self.job.fingerprint]["cost"])
        self.assertEqual(self.db.rows[self.job.fingerprint]["status"],"uncertain")
        self.run_jobs()
        post.assert_called_once()

    @patch("ppk_models.requests.post")
    def test_storage_unavailable(self, post):
        self.db.call = lambda *a, **kw: {}["missing"]
        with self.assertRaises(KeyError):
            self.run_jobs()
        post.assert_not_called()

    def test_pricing(self):
        keys, versions = load_config({"PPK_OPENAI_KEY":"dummy", "PPK_GEMINI_KEY":"dummy",
                                      "PPK_GEMINI_MODEL":"unpriced"}.get)
        self.assertEqual(set(keys), {"OpenAI"})
        changed = c.Job(self.job.meeting, "OpenAI", versions["OpenAI"],
                        {"guncel":{1:"Hello"}, "onceki":{1:"New prior"}})
        self.assertNotEqual(self.job.fingerprint, changed.fingerprint)
        self.assertIsNone(changed.cost({}))

    def test_app(self):
        from streamlit.testing.v1 import AppTest
        ui = AppTest.from_string("""
import pandas as pd
import ppk_reviews as ui
from types import SimpleNamespace
from test_ppk_lab import sample
from ppk_analysis import history
frame, details = history(*sample(),str)
details[2][0]["Cümle"] = "Different meeting"
state = dict(state='ok', limit=5000000, spent=0, rows=[])
client = SimpleNamespace(rpc=lambda *a:SimpleNamespace(execute=lambda: SimpleNamespace(data=state)))
settings = {'PPK_OPENAI_KEY':'dummy','PPK_CLAUDE_KEY':'dummy','PPK_GEMINI_KEY':'dummy'}
jobs=ui.build_jobs(frame,details,ui.load_config(settings.get)[1])
for job in jobs[-3:]:
 state['rows'].append(dict(fingerprint=job.fingerprint, provider=job.provider,model=job.model,
  created_at='2026-01-01T00:00:00+00:00',meeting=job.meeting,status='done',usage_data={},cost=1,
  result=dict(ton=35,kanit=[1],gerekce='demo',degisim=-5,yonlendirme=10)))
ui.show(frame, details, 3, 0., client, settings.get)
""").run(timeout=30)
        self.assertFalse(ui.exception)
        self.assertEqual(len(ui.button),0)
        ui.radio[0].set_value("Tüm toplantılar").run()
        self.assertFalse(ui.exception)
        self.assertEqual(len(ui.button),1)
        self.assertTrue(any('6 yeni istek' in x.value for x in ui.markdown))


if __name__ == "__main__":
    unittest.main()
