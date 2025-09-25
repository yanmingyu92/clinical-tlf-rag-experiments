#!/usr/bin/env python3
"""
Advanced RAG System with Hybrid Retrieval and Reranking
"""

import logging
from typing import List, Dict, Any, Tuple
from .vector_rag_system import VectorRAGSystem

# Optional dependencies
try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False
    CrossEncoder = None

logger = logging.getLogger(__name__)

class AdvancedRAGSystem(VectorRAGSystem):
    """Advanced RAG system with hybrid retrieval, reranking, and query expansion"""
    
    def __init__(self, config_path: str = "config/vector_rag_config.json"):
        """Initialize advanced RAG system"""
        super().__init__(config_path)
        
        # Initialize cross-encoder for reranking
        self.cross_encoder = None
        self._init_cross_encoder()
        
        # Clinical domain terms for query expansion
        self.clinical_terms = self._load_clinical_terms()
        
        logger.info("✅ Advanced RAG system initialized")
    
    def _init_cross_encoder(self):
        """Initialize cross-encoder for reranking"""
        if not CROSS_ENCODER_AVAILABLE:
            logger.warning("CrossEncoder not available, reranking will be disabled")
            self.cross_encoder = None
            return

        try:
            # Use a general cross-encoder (medical domain ones may not be available)
            self.cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
            logger.info("✅ Cross-encoder initialized for reranking")
        except Exception as e:
            logger.warning(f"Cross-encoder initialization failed: {e}")
            self.cross_encoder = None
    
    def _load_clinical_terms(self) -> Dict[str, List[str]]:
        """Load clinical domain terms for query expansion"""
        return {
            "demographics": ["age", "gender", "race", "ethnicity", "baseline", "characteristics"],
            "adverse_events": ["AE", "SAE", "TEAE", "system organ class", "SOC", "preferred term", "PT"],
            "laboratory": ["lab", "laboratory", "hematology", "chemistry", "urinalysis", "vital signs"],
            "efficacy": ["endpoint", "primary", "secondary", "response", "survival", "progression"],
            "disposition": ["randomized", "completed", "discontinued", "withdrawn", "safety population"]
        }
    
    def retrieve_context_hybrid_rerank(self, query: str, top_k: int = 3, rerank_top: int = 10) -> str:
        """Hybrid retrieval with cross-encoder reranking"""
        
        try:
            # Step 1: Vector retrieval (get more candidates)
            vector_candidates = self._vector_retrieval(query, top_k * 2)
            
            # Step 2: Keyword retrieval
            keyword_candidates = self._keyword_retrieval(query, top_k)
            
            # Step 3: Combine and deduplicate
            all_candidates = self._combine_candidates(vector_candidates, keyword_candidates)
            
            # Step 4: Cross-encoder reranking
            if self.cross_encoder and len(all_candidates) > rerank_top:
                reranked = self._rerank_candidates(query, all_candidates, rerank_top)
            else:
                reranked = all_candidates[:rerank_top]
            
            return self._format_advanced_context(query, reranked, "HYBRID_RERANK")
            
        except Exception as e:
            logger.error(f"Hybrid rerank retrieval failed: {e}")
            return self._fallback_context()
    
    def retrieve_context_query_expansion(self, query: str, top_k: int = 3) -> str:
        """Query expansion with domain-specific terms"""
        try:
            # Expand query with clinical terms
            expanded_query = self._expand_query(query)
            logger.info(f"Expanded query: {expanded_query}")
            
            # Use expanded query for retrieval
            return self.retrieve_context(expanded_query, top_k)
            
        except Exception as e:
            logger.error(f"Query expansion failed: {e}")
            return self.retrieve_context(query, top_k)
    
    def retrieve_context_adaptive(self, query: str, relevance_threshold: float = 0.7, 
                                 max_context: int = 5) -> str:
        """Adaptive context window with relevance filtering"""
        try:
            # Get candidates with scores
            candidates = self._vector_retrieval_with_scores(query, max_context * 2)
            
            # Filter by relevance threshold
            relevant_candidates = [
                (template, score) for template, score in candidates 
                if score >= relevance_threshold
            ]
            
            # Adaptive context size based on relevance
            if len(relevant_candidates) == 0:
                # Lower threshold if no results
                relevant_candidates = candidates[:2]
            elif len(relevant_candidates) > max_context:
                # Take top results if too many
                relevant_candidates = relevant_candidates[:max_context]
            
            return self._format_adaptive_context(query, relevant_candidates)
            
        except Exception as e:
            logger.error(f"Adaptive context failed: {e}")
            return self.retrieve_context(query, max_context)
    
    def _vector_retrieval(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Vector-based retrieval"""
        # Use parent class method
        context = self.retrieve_context(query, top_k)
        # Parse context back to template list (simplified)
        return self.templates[:top_k]
    
    def _keyword_retrieval(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Keyword-based retrieval"""
        query_lower = query.lower()
        scored_templates = []
        
        for template in self.templates:
            score = 0
            template_text = str(template).lower()
            
            # Simple keyword matching
            for word in query_lower.split():
                if word in template_text:
                    score += 1
            
            if score > 0:
                scored_templates.append((template, score))
        
        # Sort by score and return top_k
        scored_templates.sort(key=lambda x: x[1], reverse=True)
        return [template for template, _ in scored_templates[:top_k]]
    
    def _combine_candidates(self, vector_candidates: List[Dict[str, Any]], 
                           keyword_candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Combine and deduplicate candidates"""
        seen_ids = set()
        combined = []
        
        # Add vector candidates first
        for template in vector_candidates:
            template_id = template.get("metadata", {}).get("table_id", str(hash(str(template))))
            if template_id not in seen_ids:
                seen_ids.add(template_id)
                combined.append(template)
        
        # Add keyword candidates
        for template in keyword_candidates:
            template_id = template.get("metadata", {}).get("table_id", str(hash(str(template))))
            if template_id not in seen_ids:
                seen_ids.add(template_id)
                combined.append(template)
        
        return combined
    
    def _rerank_candidates(self, query: str, candidates: List[Dict[str, Any]], 
                          top_k: int) -> List[Dict[str, Any]]:
        """Rerank candidates using cross-encoder"""
        if not self.cross_encoder:
            return candidates[:top_k]
        
        try:
            # Prepare query-candidate pairs
            pairs = []
            for candidate in candidates:
                candidate_text = str(candidate)[:500]  # Truncate for efficiency
                pairs.append([query, candidate_text])
            
            # Get reranking scores
            scores = self.cross_encoder.predict(pairs)
            
            # Sort by scores
            scored_candidates = list(zip(candidates, scores))
            scored_candidates.sort(key=lambda x: x[1], reverse=True)
            
            return [candidate for candidate, _ in scored_candidates[:top_k]]
            
        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            return candidates[:top_k]
    
    def _expand_query(self, query: str) -> str:
        """Expand query with domain-specific terms"""
        query_lower = query.lower()
        expanded_terms = []
        
        for domain, terms in self.clinical_terms.items():
            for term in terms:
                if term.lower() in query_lower:
                    # Add related terms from the same domain
                    related_terms = [t for t in terms if t.lower() != term.lower()]
                    expanded_terms.extend(related_terms[:2])  # Add up to 2 related terms
        
        if expanded_terms:
            return f"{query} {' '.join(expanded_terms)}"
        return query
    
    def _vector_retrieval_with_scores(self, query: str, top_k: int) -> List[Tuple[Dict[str, Any], float]]:
        """Vector retrieval with similarity scores"""
        try:
            # Get query embedding
            query_embedding = self.model.encode([query])
            
            # Search in index
            scores, indices = self.index.search(query_embedding, top_k)
            
            # Return templates with scores
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.templates):
                    results.append((self.templates[idx], float(score)))
            
            return results
            
        except Exception as e:
            logger.error(f"Vector retrieval with scores failed: {e}")
            return [(template, 0.5) for template in self.templates[:top_k]]
    
    def _format_advanced_context(self, query: str, templates: List[Dict[str, Any]], method: str) -> str:
        """Format context with advanced method information"""
        context_parts = [f"ADVANCED RAG CONTEXT ({method})"]
        context_parts.append(f"Query: {query}")
        context_parts.append(f"Retrieved {len(templates)} relevant templates:")
        
        for i, template in enumerate(templates, 1):
            title = template.get("metadata", {}).get("title", f"Template {i}")
            context_parts.append(f"{i}. {title}")
        
        return "\n".join(context_parts)
    
    def _format_adaptive_context(self, query: str, candidates: List[Tuple[Dict[str, Any], float]]) -> str:
        """Format adaptive context with relevance scores"""
        context_parts = [f"ADAPTIVE RAG CONTEXT"]
        context_parts.append(f"Query: {query}")
        context_parts.append(f"Retrieved {len(candidates)} relevant templates:")
        
        for i, (template, score) in enumerate(candidates, 1):
            title = template.get("metadata", {}).get("title", f"Template {i}")
            context_parts.append(f"{i}. {title} (relevance: {score:.3f})")
        
        return "\n".join(context_parts)
    
    def _fallback_context(self) -> str:
        """Fallback context when advanced methods fail"""
        return """
FALLBACK CONTEXT (Advanced RAG unavailable):
- Follow FDA CSR guidelines for clinical trial tables
- Include appropriate statistical summaries
- Use CDISC ADaM variable naming conventions
- Add relevant footnotes and data source information
"""
