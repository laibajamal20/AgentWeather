
import os
import time

from dotenv import load_dotenv
from groq import Groq

from agents.agent_logger import AgentLogger


class ReportAgent:

    def __init__(self):
        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env")

        self.client = Groq(api_key=api_key)
        self.model = "openai/gpt-oss-20b"
        self.logger = AgentLogger()

    def generate_report(self, forecast, alerts):

        summary = {
            "average_temperature": round(
                forecast["temperature_c"].mean(), 1
            ),
            "minimum_temperature": round(
                forecast["temperature_c"].min(), 1
            ),
            "maximum_temperature": round(
                forecast["temperature_c"].max(), 1
            ),
            "average_aqi": round(forecast["aqi"].mean(), 1),
            "maximum_aqi": round(forecast["aqi"].max(), 1),
            "maximum_wind_speed": round(
                forecast["wind_speed_mps"].max(), 1
            ),
            "alerts": alerts
        }

        prompt = f"""
Create a concise 24-hour weather report for Karachi.

Use only the following forecast information:
{summary}

Include:
1. General weather overview.
2. Temperature and air quality summary.
3. Important weather alerts.
4. Practical precautions where relevant.

Do not invent weather conditions or values.
Clearly distinguish forecast information from advice.
"""

        start_time = time.perf_counter()

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a professional weather reporting assistant."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3
            )

            report = response.choices[0].message.content

            self.logger.log_call(
                agent="ReportAgent",
                prompt=prompt,
                response=report,
                latency=time.perf_counter() - start_time,
                status="success"
            )

            return report

        except Exception as error:
            self.logger.log_call(
                agent="ReportAgent",
                prompt=prompt,
                response=str(error),
                latency=time.perf_counter() - start_time,
                status="failed"
            )
            raise
