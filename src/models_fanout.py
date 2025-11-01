# src/models_fanout.py
"""
Pydantic models for fan-out query API.
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict


class FanoutQueryRequest(BaseModel):
    """Fan-out query request."""
    query: str = Field(..., description="Search query", min_length=1)
    mode: Optional[str] = Field(
        None,
        description="Retrieval mode: 'standard' or 'ultra'"
    )
    top_k: Optional[int] = Field(
        10,
        ge=1,
        le=30,
        description="Total number of unique documents to return"
    )
    num_fanouts: Optional[int] = Field(
        5,
        ge=3,
        le=10,
        description="Number of fan-out queries to generate"
    )
    consensus_threshold: Optional[int] = Field(
        3,
        ge=2,
        le=8,
        description="Min fan-outs for article to be consensus"
    )
    use_lexical: Optional[bool] = Field(
        False,
        description="Add BM25 boost (slower)"
    )


class FanoutInfo(BaseModel):
    """Information about a fan-out query."""
    query: str
    purpose: str


class FanoutStats(BaseModel):
    """Statistics about fan-out process."""
    num_fanouts: int
    fanouts: List[FanoutInfo]
    num_consensus: int
    consensus_threshold: int
    total_unique: int


class ConsensusDocument(BaseModel):
    """Document that appeared in multiple fan-outs."""
    id: str
    title: str
    text: str
    summary: str
    url: str
    score: float
    original_score: float
    fanout_appearances: int
    relevance: Optional[str] = None


class FanoutQueryResponse(BaseModel):
    """Fan-out query response."""
    answer: str
    consensus_sources: List[Dict]  # Sources from consensus docs
    other_sources: List[Dict]  # Other top sources
    confidence: str
    consensus_docs: List[ConsensusDocument]
    all_retrieved: List[Dict]  # All unique retrieved docs
    fanout_stats: FanoutStats
    metadata: Dict