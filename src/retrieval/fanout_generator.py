
"""
Generate fan-out queries for multi-perspective retrieval.
Uses Ollama to generate concept-based queries from original query.
"""
import requests
import json
from typing import List, Dict


class FanoutGenerator:
    """Generate fan-out queries using Ollama."""
    
    def __init__(
        self,
        model: str = "qwen2.5:1.5b",
        base_url: str = "http://localhost:11434",
        num_fanouts: int = 5
    ):
        self.model = model
        self.base_url = base_url
        self.api_url = f"{base_url}/api/generate"
        self.num_fanouts = num_fanouts
        
        
        try:
            response = requests.get(f"{base_url}/api/tags", timeout=2)
            if response.status_code == 200:
                print(f"Fanout Generator connected to Ollama")
            else:
                print(f"Ollama connection warning")
        except:
            print(f" Cannot connect to Ollama for fanout generation")
    
    def generate_fanouts(self, query: str) -> List[Dict[str, str]]:
        """
        Generate fan-out queries from original query.
        
        Args:
            query: Original user query
        
        Returns:
            List of dicts with 'query' and 'purpose' keys
            Example: [
                {"query": "caramelization chemistry", "purpose": "understand chemical process"},
                {"query": "sugar cooking temperature", "purpose": "learn safe cooking temps"},
                ...
            ]
        """
        prompt = self._build_prompt(query)
        
        try:
            response = requests.post(
                self.api_url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,  
                        "num_predict": 400,
                    }
                },
                timeout=15
            )
            
            if response.status_code != 200:
                print(f" Fanout generation failed: {response.status_code}")
                return self._fallback_fanouts(query)
            
            result = response.json()
            answer = result.get('response', '').strip()
            
            
            fanouts = self._parse_fanouts(answer)
            
            if not fanouts:
                print(f" Failed to parse fanouts, using fallback")
                return self._fallback_fanouts(query)
            
            print(f"   Generated {len(fanouts)} fan-out queries")
            return fanouts
            
        except Exception as e:
            print(f"Error generating fanouts: {e}")
            return self._fallback_fanouts(query)
    
    def _build_prompt(self, query: str) -> str:
        """Build prompt for fan-out generation."""
        return f"""Generate {self.num_fanouts} fan-out search queries for Wikipedia to answer this question: "{query}"

Each fan-out should target a different CONCEPT or ASPECT needed to answer the question.

Requirements:
1. Each query should be 2-5 words (Wikipedia article titles are short)
2. Focus on CONCEPTS, not rephrasing the question
3. Target different Wikipedia article clusters (process, safety, tools, history, etc.)
4. Output ONLY valid JSON, nothing else

Output format (ONLY JSON, no other text):
[
  {{"query": "caramelization chemistry", "purpose": "understand chemical process"}},
  {{"query": "sugar cooking temperature", "purpose": "safe temperature ranges"}},
  {{"query": "caramel recipe steps", "purpose": "cooking procedure"}},
  {{"query": "kitchen safety sugar", "purpose": "safety precautions"}},
  {{"query": "candy making equipment", "purpose": "required tools"}}
]

Generate fan-outs for: "{query}"

JSON output:"""
    
    def _parse_fanouts(self, response: str) -> List[Dict[str, str]]:
        """Parse JSON response from LLM."""
        try:
            
            start = response.find('[')
            end = response.rfind(']') + 1
            
            if start == -1 or end == 0:
                return []
            
            json_str = response[start:end]
            fanouts = json.loads(json_str)
            
            
            if not isinstance(fanouts, list):
                return []
            
            valid_fanouts = []
            for item in fanouts:
                if isinstance(item, dict) and 'query' in item and 'purpose' in item:
                    valid_fanouts.append({
                        'query': item['query'].strip(),
                        'purpose': item['purpose'].strip()
                    })
            
            return valid_fanouts[:self.num_fanouts]
            
        except json.JSONDecodeError as e:
            print(f"  JSON parse error: {e}")
            return []
        except Exception as e:
            print(f" Fanout parse error: {e}")
            return []
    
    def _fallback_fanouts(self, query: str) -> List[Dict[str, str]]:
        """
        Fallback: generate simple keyword-based fan-outs.
        Used when LLM fails.
        """
        words = query.lower().split()
        
        
        stop_words = {'how', 'do', 'i', 'what', 'is', 'the', 'a', 'an', 'to', 'my', 'at', 'in'}
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        
        if not keywords:
            return [{"query": query, "purpose": "main query"}]
        
        
        fanouts = [
            {"query": query, "purpose": "original query"}
        ]
        
        
        if len(keywords) >= 2:
            fanouts.append({
                "query": " ".join(keywords[:2]),
                "purpose": "key concepts"
            })
        
        if len(keywords) >= 3:
            fanouts.append({
                "query": " ".join(keywords[1:3]),
                "purpose": "related concepts"
            })
        
        for kw in keywords[:2]:
            fanouts.append({
                "query": kw,
                "purpose": f"concept: {kw}"
            })
        
        return fanouts[:self.num_fanouts]


_FANOUT_GENERATOR = None

def get_fanout_generator(
    model: str = "qwen2.5:1.5b",
    num_fanouts: int = 5
) -> FanoutGenerator:
    """Get cached fanout generator."""
    global _FANOUT_GENERATOR
    
    if _FANOUT_GENERATOR is None:
        _FANOUT_GENERATOR = FanoutGenerator(model=model, num_fanouts=num_fanouts)
    
    return _FANOUT_GENERATOR