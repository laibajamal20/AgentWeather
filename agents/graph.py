
from langgraph.graph import StateGraph, START, END

from agents.state import AgentState
from agents.forecast_agent import forecast_wind_speed


def build_agent_graph():
    """Build the AgentWeather multi-agent workflow."""

    workflow = StateGraph(AgentState)

    # Register the Forecast Agent.
    workflow.add_node(
        "forecast_agent",
        forecast_wind_speed
    )

    # Define workflow execution.
    workflow.add_edge(START, "forecast_agent")
    workflow.add_edge("forecast_agent", END)

    return workflow.compile()


agent_graph = build_agent_graph()
