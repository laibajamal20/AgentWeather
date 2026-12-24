
from langgraph.graph import StateGraph, START, END

from agents.state import WeatherState
from agents.forecast_agent import ForecastAgent
from agents.alert_agent import AlertAgent
from agents.report_agent import ReportAgent
from agents.drift_agent import DriftAgent


class WeatherWorkflow:

    def __init__(self):
        self.forecast_agent = ForecastAgent()
        self.alert_agent = AlertAgent()
        self.report_agent = ReportAgent()
        self.drift_agent = DriftAgent()

    def forecast_node(self, state):
        forecast = self.forecast_agent.predict(state["recent_data"])
        return {"forecast": forecast}

    def alert_node(self, state):
        alerts = self.alert_agent.generate_alerts(state["forecast"])
        return {"alerts": alerts}

    def report_node(self, state):
        report = self.report_agent.generate_report(
            state["forecast"],
            state["alerts"]
        )
        return {"report": report}

    def drift_node(self, state):
        results = self.drift_agent.detect_drift(
            state["reference_data"],
            state["recent_data"]
        )
        return {"drift_results": results}

    def build(self):

        graph = StateGraph(WeatherState)

        graph.add_node("forecast", self.forecast_node)
        graph.add_node("alerts", self.alert_node)
        graph.add_node("report", self.report_node)
        graph.add_node("drift", self.drift_node)

        graph.add_edge(START, "forecast")
        graph.add_edge("forecast", "alerts")
        graph.add_edge("alerts", "report")
        graph.add_edge("report", "drift")
        graph.add_edge("drift", END)

        return graph.compile()
