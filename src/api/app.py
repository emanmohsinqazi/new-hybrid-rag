import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
import uvicorn

from src.models import (
    QueryRequest, QueryResponse, HealthResponse, ConfigResponse,
    Source, RetrievedDocument
)
from src.models_fanout import FanoutInfo, FanoutStats
from src.config import get_config, DEFAULT_MODE, FINAL_K
from src.retrieval.hybrid_retriever import get_hybrid_retriever
from src.retrieval.fanout_retriever import get_fanout_retriever
from src.evaluation.relevance_filter import get_relevance_filter
from src.generation.answer_generator import get_answer_generator
from src.generation.ollama_answer_generator import get_ollama_generator


# ============================================================================
# INITIALIZE APP
# ============================================================================

app = FastAPI(
    title="Clean Wikipedia RAG API",
    description=(
        "Fast semantic search over 7M Wikipedia articles. "
        "Dual-mode support: standard (full quality) or ultra (50% smaller). "
        "Optional fan-out queries for multi-perspective retrieval."
    ),
    version="2.1.0"
)


# ============================================================================
# GLOBAL INSTANCES (loaded once at startup)
# ============================================================================

_STANDARD_RETRIEVER = None
_ULTRA_RETRIEVER = None
_STANDARD_FANOUT = None
_ULTRA_FANOUT = None
_RELEVANCE_FILTER = None
_ANSWER_GENERATOR = None
_OLLAMA_GENERATOR = None


@app.on_event("startup")
async def startup():
    """Pre-load models at startup for fast queries."""
    global _STANDARD_RETRIEVER, _ULTRA_RETRIEVER, _STANDARD_FANOUT, _ULTRA_FANOUT
    global _RELEVANCE_FILTER, _ANSWER_GENERATOR, _OLLAMA_GENERATOR
    
    print("="*70)
    print("🚀 Starting Clean Wikipedia RAG API")
    print("="*70)
    
    # Pre-load both modes (if available)
    print("\n📦 Pre-loading retrieval modes...")
    
    # Try standard
    try:
        print("\n1️⃣  Loading STANDARD mode (768D, full quality)...")
        _STANDARD_RETRIEVER = get_hybrid_retriever('standard')
        try:
            _STANDARD_FANOUT = get_fanout_retriever('standard')
            print("   ✅ Fan-out available for standard mode")
        except:
            print("   ⚠️  Fan-out not available for standard mode")
            _STANDARD_FANOUT = None
    except FileNotFoundError as e:
        print(f"   ⚠️  Standard mode not available: {e}")
        _STANDARD_RETRIEVER = None
        _STANDARD_FANOUT = None
    
    # Try ultra
    try:
        print("\n2️⃣  Loading ULTRA mode (192D, 50% smaller)...")
        _ULTRA_RETRIEVER = get_hybrid_retriever('ultra')
        try:
            _ULTRA_FANOUT = get_fanout_retriever('ultra')
            print("   ✅ Fan-out available for ultra mode")
        except:
            print("   ⚠️  Fan-out not available for ultra mode")
            _ULTRA_FANOUT = None
    except FileNotFoundError as e:
        print(f"   ⚠️  Ultra mode not available: {e}")
        _ULTRA_RETRIEVER = None
        _ULTRA_FANOUT = None
    
    # Check if at least one mode is available
    if _STANDARD_RETRIEVER is None and _ULTRA_RETRIEVER is None:
        raise RuntimeError("No retrieval mode available! Check your index paths.")
    
    # Load filter and generators
    print("\n3️⃣  Loading relevance filter...")
    _RELEVANCE_FILTER = get_relevance_filter()
    
    print("\n4️⃣  Loading OpenAI answer generator...")
    try:
        _ANSWER_GENERATOR = get_answer_generator()
    except ValueError as e:
        print(f"   ⚠️  OpenAI generator not available: {e}")
        _ANSWER_GENERATOR = None
    
    print("\n5️⃣  Loading Ollama answer generator...")
    try:
        _OLLAMA_GENERATOR = get_ollama_generator(model="qwen2.5:1.5b")
    except Exception as e:
        print(f"   ⚠️  Ollama generator not available: {e}")
        _OLLAMA_GENERATOR = None
    
    print("\n" + "="*70)
    print("✅ API Ready!")
    modes = []
    if _STANDARD_RETRIEVER: modes.append("standard")
    if _ULTRA_RETRIEVER: modes.append("ultra")
    print(f"   Retrieval modes: {', '.join(modes)}")
    print(f"   Default mode: {DEFAULT_MODE}")
    fanout_modes = []
    if _STANDARD_FANOUT: fanout_modes.append("standard")
    if _ULTRA_FANOUT: fanout_modes.append("ultra")
    print(f"   Fan-out modes: {', '.join(fanout_modes) if fanout_modes else 'None'}")
    generators = []
    if _ANSWER_GENERATOR: generators.append("OpenAI")
    if _OLLAMA_GENERATOR: generators.append("Ollama")
    print(f"   Generators: {', '.join(generators) if generators else 'None'}")
    print("="*70 + "\n")


# ============================================================================
# HELPER FUNCTION FOR RETRIEVAL
# ============================================================================

def _perform_retrieval(request: QueryRequest, mode: str):
    """
    Perform retrieval (with or without fan-out).
    Returns tuple: (documents, fanout_stats or None)
    """
    # Choose retriever based on mode
    if mode == 'standard':
        if _STANDARD_RETRIEVER is None:
            raise HTTPException(
                status_code=503,
                detail="Standard mode not available. Use 'ultra' mode."
            )
        regular_retriever = _STANDARD_RETRIEVER
        fanout_retriever = _STANDARD_FANOUT
    else:
        if _ULTRA_RETRIEVER is None:
            raise HTTPException(
                status_code=503,
                detail="Ultra mode not available. Use 'standard' mode."
            )
        regular_retriever = _ULTRA_RETRIEVER
        fanout_retriever = _ULTRA_FANOUT
    
    # Use fan-out or regular retrieval
    if request.use_fanout:
        if fanout_retriever is None:
            print("  ⚠️  Fan-out requested but not available, falling back to regular retrieval")
            documents = regular_retriever.retrieve(
                query=request.query,
                top_k=request.top_k * 2,
                use_lexical=request.use_lexical
            )
            return documents, None
        
        print(f"  🔄 Using FAN-OUT retrieval")
        
        # Get custom fan-out retriever if params differ from default
        if request.num_fanouts != 5 or request.consensus_threshold != 3:
            fanout_retriever = get_fanout_retriever(
                mode=mode,
                num_fanouts=request.num_fanouts,
                consensus_threshold=request.consensus_threshold
            )
        
        # Fan-out retrieval
        fanout_result = fanout_retriever.retrieve(
            query=request.query,
            top_k=request.top_k * 2,
            use_lexical=request.use_lexical
        )
        
        documents = fanout_result['top_docs']
        fanout_stats = fanout_result['fanout_stats']
        
        return documents, fanout_stats
    else:
        print(f"  🔍 Using REGULAR retrieval")
        documents = regular_retriever.retrieve(
            query=request.query,
            top_k=request.top_k * 2,
            use_lexical=request.use_lexical
        )
        return documents, None


# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    """Redirect to docs."""
    return RedirectResponse(url="/docs")


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Query the Wikipedia knowledge base.
    
    **Modes:**
    - `standard`: Full 768D embeddings (2.2 GB, 100% quality)
    - `ultra`: 192D PCA compressed (1.1 GB, 97%+ quality)
    
    **Retrieval:**
    - Default: Fast semantic search (FAISS)
    - `use_lexical=True`: Add BM25 keyword boost (slower)
    - `use_fanout=True`: Multi-perspective fan-out queries (slower, better for complex queries)
    
    **Fan-Out Options (only if use_fanout=True):**
    - `num_fanouts`: Number of fan-out queries (3-10, default: 5)
    - `consensus_threshold`: Min fan-outs for consensus (2-8, default: 3)
    
    **Examples:**
    
    Simple query (fast):
    ```json
    {
        "query": "What is photosynthesis?",
        "mode": "ultra",
        "top_k": 5
    }
    ```
    
    Complex query with fan-out (thorough):
    ```json
    {
        "query": "how to make caramel at home",
        "mode": "ultra",
        "use_fanout": true,
        "num_fanouts": 5,
        "consensus_threshold": 3
    }
    ```
    """
    mode = request.mode or DEFAULT_MODE
    
    print(f"\n{'='*60}")
    print(f"Query: {request.query}")
    print(f"Mode: {mode.upper()}")
    print(f"Use lexical: {request.use_lexical}")
    print(f"Use fanout: {request.use_fanout}")
    if request.use_fanout:
        print(f"Fan-outs: {request.num_fanouts}, Consensus threshold: {request.consensus_threshold}")
    print(f"{'='*60}")
    
    try:
        # 1. Retrieve documents (with or without fan-out)
        documents, fanout_stats = _perform_retrieval(request, mode)
        
        if not documents:
            return QueryResponse(
                answer="No relevant information found.",
                sources=[],
                confidence="low",
                retrieved=[],
                metadata={
                    'mode': mode,
                    'num_retrieved': 0,
                    'use_lexical': request.use_lexical,
                    'use_fanout': request.use_fanout
                }
            )
        
        print(f"  📥 Retrieved {len(documents)} documents")
        
        # 2. Filter by relevance
        filtered = _RELEVANCE_FILTER.filter_results(request.query, documents)
        filtered = filtered[:FINAL_K]
        
        print(f"  ✅ Filtered to {len(filtered)} relevant documents")
        
        # 3. Generate answer
        print(f"  🤖 Generating answer...")
        result = _ANSWER_GENERATOR.generate(request.query, filtered)
        
        # 4. Format response
        retrieved_docs = [
            RetrievedDocument(
                id=doc['id'],
                title=doc['title'],
                text=doc['text'],
                summary=doc['summary'],
                url=doc['url'],
                score=doc.get('final_score', doc.get('score', 0)),
                relevance=doc.get('relevance', 'unknown'),
                is_consensus=doc.get('is_consensus'),
                fanout_appearances=doc.get('fanout_appearances')
            )
            for doc in filtered
        ]
        
        # Build metadata
        metadata = {
            'mode': mode,
            'num_retrieved': len(documents),
            'num_filtered': len(filtered),
            'use_lexical': request.use_lexical,
            'use_fanout': request.use_fanout,
            'reasoning': result['reasoning']
        }
        
        # Add fanout stats if used
        if fanout_stats:
            metadata['fanout_stats'] = {
                'num_fanouts': fanout_stats['num_fanouts'],
                'fanouts': [{'query': f['query'], 'purpose': f['purpose']} for f in fanout_stats['fanouts']],
                'num_consensus': fanout_stats['num_consensus'],
                'consensus_threshold': fanout_stats['consensus_threshold'],
                'total_unique': fanout_stats['total_unique']
            }
        
        response = QueryResponse(
            answer=result['answer'],
            sources=[
                Source(
                    title=s['title'],
                    url=s['url'],
                    score=s['score'],
                    is_consensus=s.get('is_consensus'),
                    fanout_appearances=s.get('fanout_appearances')
                )
                for s in result['sources']
            ],
            confidence=result['confidence'],
            retrieved=retrieved_docs,
            metadata=metadata
        )
        
        print(f"  ✅ Response ready (confidence: {result['confidence']})")
        print(f"{'='*60}\n")
        
        return response
        
    except Exception as e:
        print(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/ollama", response_model=QueryResponse)
async def query_ollama(request: QueryRequest):
    """
    Query using Ollama local model (free, fast, private).
    
    **Same functionality as /query but uses Ollama instead of OpenAI.**
    
    **Benefits:**
    - 🆓 Free (no API costs)
    - 🚀 Fast (local inference)
    - 🔒 Private (no data leaves your machine)
    
    **Requirements:**
    - Ollama installed: https://ollama.ai
    - Model pulled: `ollama pull qwen2.5:1.5b`
    - Ollama running: `ollama serve`
    
    **Examples:**
    
    Simple query:
    ```bash
    curl -X POST "http://localhost:8000/query/ollama" \\
      -H "Content-Type: application/json" \\
      -d '{"query": "what is photosynthesis", "mode": "ultra"}'
    ```
    
    Complex query with fan-out:
    ```bash
    curl -X POST "http://localhost:8000/query/ollama" \\
      -H "Content-Type: application/json" \\
      -d '{
        "query": "how to make caramel at home",
        "mode": "ultra",
        "use_fanout": true,
        "num_fanouts": 5
      }'
    ```
    """
    # Check if Ollama generator is available
    if _OLLAMA_GENERATOR is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Ollama generator not available. "
                "Make sure Ollama is running: ollama serve"
            )
        )
    
    mode = request.mode or DEFAULT_MODE
    
    print(f"\n{'='*60}")
    print(f"Query (Ollama): {request.query}")
    print(f"Mode: {mode.upper()}")
    print(f"Use lexical: {request.use_lexical}")
    print(f"Use fanout: {request.use_fanout}")
    if request.use_fanout:
        print(f"Fan-outs: {request.num_fanouts}, Consensus threshold: {request.consensus_threshold}")
    print(f"{'='*60}")
    
    try:
        # 1. Retrieve documents (with or without fan-out)
        documents, fanout_stats = _perform_retrieval(request, mode)
        
        if not documents:
            return QueryResponse(
                answer="No relevant information found.",
                sources=[],
                confidence="low",
                retrieved=[],
                metadata={
                    'mode': mode,
                    'num_retrieved': 0,
                    'use_lexical': request.use_lexical,
                    'use_fanout': request.use_fanout,
                    'generator': 'ollama'
                }
            )
        
        print(f"  📥 Retrieved {len(documents)} documents")
        
        # 2. Filter by relevance
        filtered = _RELEVANCE_FILTER.filter_results(request.query, documents)
        filtered = filtered[:FINAL_K]
        
        print(f"  ✅ Filtered to {len(filtered)} relevant documents")
        
        # 3. Generate answer with OLLAMA
        print(f"  🤖 Generating answer with Ollama...")
        result = _OLLAMA_GENERATOR.generate(request.query, filtered)
        
        # 4. Format response
        retrieved_docs = [
            RetrievedDocument(
                id=doc['id'],
                title=doc['title'],
                text=doc['text'],
                summary=doc['summary'],
                url=doc['url'],
                score=doc.get('final_score', doc.get('score', 0)),
                relevance=doc.get('relevance', 'unknown'),
                is_consensus=doc.get('is_consensus'),
                fanout_appearances=doc.get('fanout_appearances')
            )
            for doc in filtered
        ]
        
        # Build metadata
        metadata = {
            'mode': mode,
            'num_retrieved': len(documents),
            'num_filtered': len(filtered),
            'use_lexical': request.use_lexical,
            'use_fanout': request.use_fanout,
            'reasoning': result['reasoning'],
            'generator': 'ollama',
            'model': 'qwen2.5:1.5b'
        }
        
        # Add fanout stats if used
        if fanout_stats:
            metadata['fanout_stats'] = {
                'num_fanouts': fanout_stats['num_fanouts'],
                'fanouts': [{'query': f['query'], 'purpose': f['purpose']} for f in fanout_stats['fanouts']],
                'num_consensus': fanout_stats['num_consensus'],
                'consensus_threshold': fanout_stats['consensus_threshold'],
                'total_unique': fanout_stats['total_unique']
            }
        
        response = QueryResponse(
            answer=result['answer'],
            sources=[
                Source(
                    title=s['title'],
                    url=s['url'],
                    score=s['score'],
                    is_consensus=s.get('is_consensus'),
                    fanout_appearances=s.get('fanout_appearances')
                )
                for s in result['sources']
            ],
            confidence=result['confidence'],
            retrieved=retrieved_docs,
            metadata=metadata
        )
        
        print(f"  ✅ Response ready (confidence: {result['confidence']})")
        print(f"{'='*60}\n")
        
        return response
        
    except Exception as e:
        print(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check."""
    # Count total documents
    total_docs = 0
    if _STANDARD_RETRIEVER:
        total_docs = _STANDARD_RETRIEVER.semantic.index.ntotal
    elif _ULTRA_RETRIEVER:
        total_docs = _ULTRA_RETRIEVER.semantic.index.ntotal
    
    return HealthResponse(
        status="healthy",
        mode=DEFAULT_MODE,
        index_available={
            'standard': _STANDARD_RETRIEVER is not None,
            'ultra': _ULTRA_RETRIEVER is not None
        },
        total_documents=total_docs
    )


@app.get("/config", response_model=ConfigResponse)
async def config():
    """Get current configuration."""
    cfg = get_config(DEFAULT_MODE)
    
    return ConfigResponse(
        mode=cfg['mode'],
        dimensions=cfg['dimensions'],
        compressed=cfg['compressed'],
        top_k=FINAL_K,
        use_lexical_default=False
    )


@app.get("/stats")
async def stats():
    """Get detailed statistics."""
    stats = {
        'default_mode': DEFAULT_MODE,
        'fanout_available': {
            'standard': _STANDARD_FANOUT is not None,
            'ultra': _ULTRA_FANOUT is not None
        },
        'modes': {}
    }
    
    if _STANDARD_RETRIEVER:
        stats['modes']['standard'] = _STANDARD_RETRIEVER.get_stats()
    
    if _ULTRA_RETRIEVER:
        stats['modes']['ultra'] = _ULTRA_RETRIEVER.get_stats()
    
    return stats


# ============================================================================
# RUN SERVER
# ============================================================================

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    reload = os.getenv("RELOAD", "false").lower() == "true"
    
    uvicorn.run(
        "src.api.app:app",
        host=host,
        port=port,
        reload=reload
    )