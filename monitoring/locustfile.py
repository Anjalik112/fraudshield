"""Load test for the FraudShield API with Locust. It never triggers a paid or rate-limited LLM call:
SMS examples have no link or phone number (so the risk rule doesn't call the LLM), and /investigate is not used.

Headless run, 20 simulated users for 2 minutes, CSV results in reports/:
  locust -f monitoring/locustfile.py --host https://askulkarni-fraudshield-api.hf.space \
         --headless -u 20 -r 2 -t 2m --csv reports/load_hf
Or against Docker on your laptop:  --host http://localhost:7860
Then:  python monitoring/load_summary.py reports/load_hf_stats.csv
"""
import random

from locust import HttpUser, between, task

CASES = ["C003", "C020", "C042", "C074", "C106", "C001"]
SMS = [  # no links or numbers: MuRIL decides alone
    "Dear customer your KYC is pending please update today or your account will be blocked",
    "Diwali offer flat 40 percent off on all kurtas at our stores this weekend",
    "Hi beta I reached office safely will call you in the evening",
    "Aapka bijli bill update nahi hua hai aaj raat connection kat jayega",
    "Your OTP is valid for 10 minutes do not share it with anyone",
]


class Visitor(HttpUser):
    wait_time = between(1, 3)   # a person reading the page between clicks

    @task(1)
    def health(self):
        self.client.get("/health")

    @task(2)
    def list_cases(self):
        self.client.get("/cases")

    @task(4)
    def open_case(self):
        self.client.get(f"/case/{random.choice(CASES)}", name="/case/{id}")

    @task(3)
    def check_sms(self):
        self.client.post("/sms", json={"text": random.choice(SMS)})
