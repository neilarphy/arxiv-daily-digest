import os
import random

from locust import HttpUser, between, task

SEED_BASE = 10**12
ONBOARD_BASE = 2 * 10**12
USERS = int(os.environ.get("SEED_USERS", "1000"))
BATCH = os.environ.get("LOAD_BATCH", "2026-09-28")
DESCRIPTIONS = [
    "Recommender systems, learning to rank and retrieval-augmented generation",
    "Graph neural networks for molecules and materials discovery",
    "Reinforcement learning for robotics and continuous control",
    "Efficient inference of large language models: quantization and sparsity",
    "Evaluation and safety of LLM agents and tool use",
]


class Reader(HttpUser):
    wait_time = between(0.5, 1.5)

    def on_start(self) -> None:
        self.user_id = SEED_BASE + random.randrange(USERS)
        self.impressions: list[int] = []

    @task(12)
    def digest(self) -> None:
        response = self.client.get(
            f"/users/{self.user_id}/digest",
            params={"batch": BATCH},
            name="GET /users/[id]/digest",
        )
        if response.status_code == 200:
            self.impressions = [i["impression_id"] for i in response.json()["items"]]

    @task(5)
    def react(self) -> None:
        if self.impressions:
            self.client.post(
                "/reactions",
                json={
                    "impression_id": random.choice(self.impressions),
                    "action": random.choice(["save", "skip"]),
                },
                name="POST /reactions",
            )

    @task(3)
    def click(self) -> None:
        if self.impressions:
            self.client.get(
                f"/r/{random.choice(self.impressions)}",
                allow_redirects=False,
                name="GET /r/[id]",
            )


class Onboarder(HttpUser):
    wait_time = between(0.5, 1.5)

    @task
    def onboard(self) -> None:
        user_id = ONBOARD_BASE + random.randrange(10**9)
        self.client.post(
            "/users",
            json={
                "id": user_id,
                "description": f"{random.choice(DESCRIPTIONS)}, case {user_id}",
                "keywords": ["ranking", "graph"],
            },
            name="POST /users",
        )
