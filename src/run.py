"""
Entry point: orchestrate the multi-agent research workflow.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, StateGraph

logger = logging.getLogger(__name__)


@dataclass
class ResearchState:
    """Mutable state passed across agent nodes."""

    query: str
    sub_questions: list[str]
    source_pool: list[dict[str, Any]]
    draft_report: str
    citations: dict[str, list[str]]  # sentence_id -> [source_ids]
    contradictions: list[dict[str, Any]]
    coverage_score: float
    final_report: str | None
    refusal: str | None


def planner_node(state: ResearchState) -> ResearchState:
    """Decompose the query into sub-questions."""
    # TODO: structured-output decomposition via Pydantic schema
    raise NotImplementedError("Planner agent in Phase 3")


def retrieval_node(state: ResearchState) -> ResearchState:
    """Retrieve sources for each sub-question."""
    # TODO: Tavily + ChromaDB retrieval, dedup by URL + content hash
    raise NotImplementedError("Retrieval agent in Phase 3")


def synthesis_node(state: ResearchState) -> ResearchState:
    """Generate the report with sentence-level citations."""
    # TODO: constrained decoding with citation schema enforcement
    raise NotImplementedError("Synthesis agent in Phase 3")


def verifier_node(state: ResearchState) -> ResearchState:
    """Cross-check claims against cited sources; flag contradictions."""
    # TODO: NLI-based entailment over (claim, source-snippet) pairs
    raise NotImplementedError("Verifier agent in Phase 4")


def coverage_gate(state: ResearchState) -> str:
    """Decide whether to emit final report or refusal."""
    threshold = 0.70
    if state.coverage_score >= threshold:
        return "emit"
    return "refuse"


def build_graph() -> StateGraph:
    """Wire the four agents into the LangGraph workflow."""
    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("synthesis", synthesis_node)
    graph.add_node("verifier", verifier_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "retrieval")
    graph.add_edge("retrieval", "synthesis")
    graph.add_edge("synthesis", "verifier")
    graph.add_conditional_edges(
        "verifier",
        coverage_gate,
        {"emit": END, "refuse": END},
    )
    return graph.compile()


def main(query: str) -> None:
    logging.basicConfig(level=logging.INFO)
    workflow = build_graph()
    initial_state = ResearchState(
        query=query,
        sub_questions=[],
        source_pool=[],
        draft_report="",
        citations={},
        contradictions=[],
        coverage_score=0.0,
        final_report=None,
        refusal=None,
    )
    result = workflow.invoke(initial_state)
    logger.info("Workflow completed: %s", "refusal" if result.refusal else "emit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, required=True)
    args = parser.parse_args()
    main(args.query)