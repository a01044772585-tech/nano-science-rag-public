"""Orthogonal question-type and reasoning-hop taxonomy."""
from __future__ import annotations

import re


QUESTION_TYPES = {"factual", "reasoning", "true_false"}
HOP_TYPES = {"single_hop", "multi_hop"}

# English auxiliaries indicate a yes/no question only when they open the
# question.  The old unanchored expression classified ordinary questions such
# as "What are ..." and "How does ..." as true/false questions.
_TRUE_FALSE = re.compile(
    r"是否|是不是|能否|有没有|对不对|正确吗|成立吗|true\s*or\s*false"
    r"|^\s*(?:is|are|was|were|does|do|did|can|could|has|have)\b",
    re.I,
)
_REASONING = re.compile(r"为什么|为何|如何影响|机理|机制|比较|对比|区别|关系|关联|推导|计算|解释|导致|原因|why|mechanis|compare|difference|relationship|infer|calculate", re.I)
_MULTIHOP = re.compile(r"比较|对比|分别|共同|跨论文|正文.{0,5}SI|SI.{0,5}正文|汇总|推导|关系|关联|影响|机制|为何|为什么|异同|versus|compare|relationship|mechanism", re.I)


def infer_question_type(question: str) -> str:
    if _TRUE_FALSE.search(question):
        return "true_false"
    if _REASONING.search(question):
        return "reasoning"
    return "factual"


def infer_hop_type(question: str) -> str:
    return "multi_hop" if _MULTIHOP.search(question) or question.count("？") + question.count("?") > 1 else "single_hop"
