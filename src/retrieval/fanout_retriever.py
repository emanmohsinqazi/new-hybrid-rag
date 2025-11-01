"""
Fan-out retriever: retrieve documents across multiple query perspectives,
then boost documents that appear in multiple fan-outs.
"""
from typing import List, Dict
from collections import Counter, defaultdict

from src.retrieval.fanout_generator import get_fanout_generator
from src.retrieval.hybrid_retriever import get_hybrid_retriever
from src.config import get_retrieval_config


class FanoutRetriever:
    """
    Multi-perspective retrieval using fan-out queries.
    
    Process:
    1. Generate 5 fan-out queries from original query
    2. Retrieve top K articles for each fan-out
    3. Identify "consensus" articles (appear in multiple fan-outs)
    4. Return: consensus articles (full text) + top scoring unique articles
    """
    
    def __init__(
        self,
        mode: str = 'ultra',
        num_fanouts: int = 5,
        per_fanout_k: int = 10,
        consensus_threshold: int = 3
    ):
        """
        Initialize fan-out retriever.
        
        Args:
            mode: 'standard' or 'ultra'
            num_fanouts: Number of fan-out queries to generate
            per_fanout_k: Top K articles per fan-out
            consensus_threshold: Min fan-outs for article to be "consensus"
        """
        self.mode = mode
        self.num_fanouts = num_fanouts
        self.per_fanout_k = per_fanout_k
        self.consensus_threshold = consensus_threshold
        
        
        self.fanout_gen = get_fanout_generator(num_fanouts=num_fanouts)
        self.retriever = get_hybrid_retriever(mode)
        self.cfg = get_retrieval_config()
        
        print(f"Fan-out Retriever initialized:")
        print(f"  Mode: {mode.upper()}")
        print(f"  Fan-outs: {num_fanouts}")
        print(f"  Per fan-out K: {per_fanout_k}")
        print(f"  Consensus threshold: {consensus_threshold}")
    
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        use_lexical: bool = False
    ) -> Dict:
        """
        Fan-out retrieval.
        
        Args:
            query: Original user query
            top_k: Total number of unique articles to return
            use_lexical: Use lexical boost in retrieval
        
        Returns:
            Dict with:
                - consensus_docs: Articles in multiple fan-outs (full text)
                - top_docs: Top scoring unique articles
                - all_docs: All unique articles sorted by score
                - fanout_stats: Statistics about fan-out process
        """
        print(f"\n{'='*60}")
        print(f"Fan-out retrieval: {query}")
        print(f"{'='*60}")
        
        
        print(f"\nGenerating {self.num_fanouts} fan-out queries...")
        fanouts = self.fanout_gen.generate_fanouts(query)
        
        if not fanouts:
            print(f" No fan-outs generated, falling back to direct retrieval")
            docs = self.retriever.retrieve(query, top_k, use_lexical)
            return {
                'consensus_docs': [],
                'top_docs': docs,
                'all_docs': docs,
                'fanout_stats': {
                    'num_fanouts': 0,
                    'fanouts': [],
                    'num_consensus': 0,
                    'consensus_threshold': self.consensus_threshold
                }
            }
        
        
        for i, fo in enumerate(fanouts, 1):
            print(f"  {i}. [{fo['query']}] - {fo['purpose']}")
        
        
        print(f"\n Retrieving {self.per_fanout_k} articles per fan-out...")
        
        fanout_results = {}
        doc_appearances = Counter() 
        all_docs_map = {}  
        
        for i, fanout in enumerate(fanouts, 1):
            print(f"\n  Fan-out {i}/{len(fanouts)}: {fanout['query']}")
            
            
            docs = self.retriever.retrieve(
                query=fanout['query'],
                top_k=self.per_fanout_k,
                use_lexical=use_lexical
            )
            
            fanout_results[fanout['query']] = docs
            
            print(f"    Retrieved {len(docs)} documents")
            
            # Track appearances
            for doc in docs:
                doc_id = doc['id']
                doc_appearances[doc_id] += 1
                
                # Keep doc with best score across fan-outs
                if doc_id not in all_docs_map or doc['score'] > all_docs_map[doc_id]['score']:
                    all_docs_map[doc_id] = doc
        consensus_ids = set([
            doc_id for doc_id, count in doc_appearances.items()
            if count >= self.consensus_threshold
        ])
        
        print(f"\nConsensus analysis:")
        print(f"  Total unique documents: {len(all_docs_map)}")
        print(f"  Consensus documents (>={self.consensus_threshold} fan-outs): {len(consensus_ids)}")
        
        # Separate consensus vs others
        consensus_docs = []
        other_docs = []
        
        for doc_id, doc in all_docs_map.items():
            appearances = doc_appearances[doc_id]
            doc['fanout_appearances'] = appearances
            doc['is_consensus'] = doc_id in consensus_ids
        
            
            if doc_id in consensus_ids:
                consensus_docs.append(doc)
            else:
                other_docs.append(doc)
        
        
        consensus_docs.sort(key=lambda x: x['score'], reverse=True)
        other_docs.sort(key=lambda x: x['score'], reverse=True)
        top_docs = consensus_docs + other_docs
        top_docs = top_docs[:top_k]
        
        all_docs = consensus_docs + other_docs
        
        print(f"\n📊 Final results:")
        print(f"  Consensus documents: {len(consensus_docs)}")
        print(f"  Total unique documents: {len(all_docs)}")
        print(f"  Returning top {len(top_docs)} documents")
        
        return {
            'consensus_docs': consensus_docs,
            'top_docs': top_docs,
            'all_docs': all_docs,
            'fanout_stats': {
                'num_fanouts': len(fanouts),
                'fanouts': fanouts,
                'num_consensus': len(consensus_ids),
                'consensus_threshold': self.consensus_threshold,
                'total_unique': len(all_docs_map)
            }
        }
    
    def get_stats(self) -> Dict:
        """Get retriever stats."""
        return {
            'mode': self.mode,
            'num_fanouts': self.num_fanouts,
            'per_fanout_k': self.per_fanout_k,
            'consensus_threshold': self.consensus_threshold
        }

_FANOUT_CACHE = {}

def get_fanout_retriever(
    mode: str = 'ultra',
    num_fanouts: int = 5,
    consensus_threshold: int = 3
) -> FanoutRetriever:
    """Get cached fan-out retriever."""
    key = f"{mode}_{num_fanouts}_{consensus_threshold}"
    
    if key not in _FANOUT_CACHE:
        _FANOUT_CACHE[key] = FanoutRetriever(
            mode=mode,
            num_fanouts=num_fanouts,
            consensus_threshold=consensus_threshold
        )
    
    return _FANOUT_CACHE[key]