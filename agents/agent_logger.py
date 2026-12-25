
import pandas as pd
from config.hopsworks_client import get_feature_store


class AgentLogger:

    def __init__(self):
        fs = get_feature_store()

        self.feature_group = fs.get_or_create_feature_group(
            name="agent_call_logs",
            version=1,
            description="LLM agent call logs including prompts, responses, latency and status.",
            primary_key=["call_id"],
            event_time="timestamp",
            online_enabled=False,
            time_travel_format="HUDI"
        )

    def log_call(self, agent, prompt, response, latency, status):

        import uuid

        log = pd.DataFrame([{
            "call_id": str(uuid.uuid4()),
            "timestamp": pd.Timestamp.now(tz="UTC").tz_localize(None),
            "agent": agent,
            "prompt": str(prompt),
            "response": str(response),
            "latency_seconds": float(latency),
            "status": status
        }])

        self.feature_group.insert(log, wait=True)

        print(f"Agent Call Log: {status}")
