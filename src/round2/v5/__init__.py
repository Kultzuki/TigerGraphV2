"""v5 agent: plan, expand, compose (Gemini 3.8 Flash).

One planner call issues every retrieval the question needs, in parallel. Code then expands the
evidence (full passages of the top articles that search only excerpted) with no model call, and
one composer call writes the answer, which code validates item by item. Only when the composition
leaves an asked result unestablished does a bounded follow-up round run, with compact context; the
best validated composition is kept, so a later round never loses a supported fact.

The TigerGraph graph, its installed queries, the tool layer (executor.py), the composer and the
validator are shared with v4; v4's ReAct loop (react_agent.py) is not used.
"""
