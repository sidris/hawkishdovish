"""Metered, single-attempt model execution. All money is integer micro-USD."""
import hashlib
import hmac
import json
from dataclasses import dataclass, field

import ppk_models as models

# Standard text prices in quarter-dollars per million tokens (input, output).
RATES = {
    ("OpenAI", "gpt-5.4-mini"): (3, 18),
    ("OpenAI", "gpt-5.4-mini-2026-03-17"): (3, 18),
    ("Claude", "claude-haiku-4-5-20251001"): (4, 20),
    ("Claude", "claude-haiku-4-5"): (4, 20),
    ("Gemini", "gemini-3.1-flash-lite"): (1, 6),
}


@dataclass(frozen=True)
class Job:
    meeting: str
    provider: str
    model: str
    data: dict = field(repr=False)

    @property
    def fingerprint(self):
        # Never include a credential. Content, previous decision, instruction and model define reuse.
        signature = [self.provider, self.model, models.message_for(self.data)]
        return hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode()).hexdigest()

    def cost(self, usage):
        n, m = usage.get("input"), usage.get("output")
        if type(n) is not int or type(m) is not int or n <= 0 or m < 0:
            return None
        a, b = RATES[self.provider, self.model]
        return (n*a + m*b + 3)//4

    @property
    def reserved(self):
        # Conservative allowance for UTF-8 input and provider framing, not a billing guarantee.
        return self.cost({"input": len(models.message_for(self.data).encode()) + 512,
                          "output": models.OUTPUT_LIMIT})


class Ledger:
    def __init__(self, client, token):
        self.client = client
        self.token = token or ""

    def call(self, op, **args):
        data = self.client.rpc("ppk_lab_ledger_v1",
                               {"op": op, "args": args, "access_token": self.token}).execute().data
        if not isinstance(data, dict) or not data.get("state"):
            raise RuntimeError("ledger")
        return data


def authorized(candidate, admin, app_password):
    return bool(admin and candidate and app_password and admin != app_password and
                hmac.compare_digest(candidate.encode(), admin.encode()))


def run_batch(ledger, jobs, keys, cap, credentials, progress):
    if not authorized(*credentials):
        return "admin", 0
    remaining = cap
    count = 0
    for i, job in enumerate(jobs):
        if not keys.get(job.provider) or (job.provider, job.model) not in RATES:
            return "settings", count
        if job.reserved > remaining:
            return "budget", count
        progress(i, job)
        claim = ledger.call("reserve", fingerprint=job.fingerprint, meeting=job.meeting,
                            provider=job.provider, model=job.model, reserved=job.reserved)
        if claim["state"] == "duplicate":
            continue
        if claim["state"] != "reserved" or not claim.get("ticket"):
            return claim["state"], count
        usage, result = {}, None
        try:
            result = models.review(job.provider, job.model, keys[job.provider], job.data, usage)
        except Exception:
            # Even a timeout may have been billed. Never retry a provider here.
            pass
        cost = job.cost(usage)
        status = "done" if result else ("invalid" if cost is not None else "uncertain")
        args = dict(fingerprint=job.fingerprint, ticket=claim["ticket"], cost=cost,
                    usage=usage, status=status, result=result)
        try:
            saved = ledger.call("finish", **args)
        except Exception:
            # Only retry the database write, with the same ticket.
            saved = ledger.call("finish", **args)
        if saved["state"] != "saved":
            return "storage", count
        count += int(result is not None)
        if status != "done" or cost is None or cost > job.reserved:
            return "check", count
        remaining -= cost
    return "done", count
