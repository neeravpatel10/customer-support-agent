"""
Multi-Agent Customer Support System — Graph State Schema

SupportState is shared by the supervisor and all 5 subgraphs.
Because every subgraph uses the same schema, they can read fields
written by earlier agents (e.g. billing reads customer_id set by triage)
without any wrapper function.

The MCP-backed billing agent uses the same schema.
"""

import operator
from typing import Annotated
from langgraph.graph import MessagesState
from langgraph.managed import RemainingSteps


class SupportState(MessagesState):
    # Managed by LangGraph — tracks how many more node invocations are allowed
    # before the graph forces termination. Required when using create_supervisor
    # with a custom state_schema in LangGraph 1.1+.
    remaining_steps: RemainingSteps

    # Written by the triage agent, read by all downstream specialists
    customer_id: str
    ticket_id: str
    category: str   # billing | technical | returns | escalation | general
    priority: str   # low | medium | high | urgent

    # Annotated with operator.add so parallel specialists can each append
    # without clobbering each other (last-write-wins problem).
    actions_taken: Annotated[list, operator.add]
