"""Deterministic retrieval benchmark; scores retrieval, not generated accuracy."""
from dataclasses import dataclass
from .retrieval import Retriever
@dataclass(frozen=True)
class Example:
    question:str
    expected_document:str|None
BENCHMARK=[
    Example("How many days of annual leave accrue?","leave.md"),
    Example("What is unused annual leave carryover?","leave.md"),
    Example("When should course completion certificates be submitted?","learning.md"),
    Example("How do I request professional course reimbursement?","learning.md"),
    Example("What is the process for approving a hiring requisition?","recruitment.md"),
    Example("How is interview feedback recorded?","recruitment.md"),
    Example("How do I fix a carburetor? ",None),
]
def evaluate(retriever:Retriever,examples=BENCHMARK,k=3):
    rows=[]
    for ex in examples:
        hits=retriever.search(ex.question,k)
        docs=[h.passage.document for h in hits]
        rank=docs.index(ex.expected_document)+1 if ex.expected_document in docs else None
        success=rank is not None if ex.expected_document else not docs
        rows.append({"question":ex.question,"expected":ex.expected_document,"retrieved":docs,"rank":rank,"success":success})
    relevant=[r for r in rows if r["expected"]]; negatives=[r for r in rows if not r["expected"]]
    return {"k":k,"questions":len(rows),"recall_at_k":sum(r["success"] for r in relevant)/len(relevant) if relevant else None,
        "mrr":sum(1/r["rank"] if r["rank"] else 0 for r in relevant)/len(relevant) if relevant else None,
        "abstention_rate":sum(r["success"] for r in negatives)/len(negatives) if negatives else None,"results":rows}
