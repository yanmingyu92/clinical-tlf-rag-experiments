#!/usr/bin/env python3
"""
Production Vector RAG System for Clinical Templates
"""

import json
import logging
import pickle
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class VectorRAGSystem:
    """Production-ready vector RAG system with FAISS indexing"""
    
    def __init__(self, config_path: str = "config/vector_rag_config.json"):
        """Initialize the vector RAG system"""
        self.config = self._load_config(config_path)
        self.model = None
        self.index = None
        self.templates = []
        self.template_texts = []
        
        # Initialize embedding model
        self._init_embedding_model()
        
        # Load or build vector index
        self._init_vector_index()
        
        logger.info(f"✅ Vector RAG system initialized with {len(self.templates)} templates")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from JSON file"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load config from {config_path}: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            "vector_rag_settings": {
                "embedding_model": "BAAI/bge-base-en-v1.5",
                "embedding_dimension": 768,
                "normalize_embeddings": True
            },
            "retrieval_settings": {
                "top_k": 3,
                "similarity_threshold": 0.0
            }
        }
    
    def _init_embedding_model(self):
        """Initialize the sentence transformer model"""
        try:
            model_name = self.config["vector_rag_settings"]["embedding_model"]
            self.model = SentenceTransformer(model_name)
            logger.info(f"✅ Loaded embedding model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    def _init_vector_index(self):
        """Initialize or load the FAISS vector index"""
        index_path = Path("data/vector_db/faiss_index.bin")
        templates_path = Path("data/vector_db/templates.pkl")
        
        if index_path.exists() and templates_path.exists():
            self._load_existing_index(index_path, templates_path)
        else:
            self._build_new_index()
    
    def _load_existing_index(self, index_path: Path, templates_path: Path):
        """Load existing FAISS index and templates"""
        try:
            self.index = faiss.read_index(str(index_path))
            with open(templates_path, 'rb') as f:
                data = pickle.load(f)
                self.templates = data['templates']
                self.template_texts = data['template_texts']
            logger.info(f"✅ Loaded existing index with {len(self.templates)} templates")
        except Exception as e:
            logger.error(f"Failed to load existing index: {e}")
            self._build_new_index()
    
    def _build_new_index(self):
        """Build new FAISS index from templates"""
        logger.info("Building new vector index...")
        
        # Load templates
        self._load_templates()
        
        if not self.templates:
            logger.error("No templates found to index")
            return
        
        # Create template texts for embedding
        self._create_template_texts()
        
        # Generate embeddings
        embeddings = self._generate_embeddings()
        
        # Build FAISS index
        self._build_faiss_index(embeddings)
        
        # Save index and templates
        self._save_index()
        
        logger.info(f"✅ Built new index with {len(self.templates)} templates")
    
    def _load_templates(self):
        """Load all templates from the templates directory"""
        templates_dir = Path("data/templates")

        # Load mock templates from template_index.json
        mock_index_file = templates_dir / "template_index.json"
        if mock_index_file.exists():
            with open(mock_index_file, 'r', encoding='utf-8') as f:
                mock_index_data = json.load(f)

            template_list = mock_index_data.get("template_index", {}).get("templates", [])
            for template_info in template_list:
                template_path = templates_dir / template_info["file"]
                if template_path.exists():
                    with open(template_path, 'r', encoding='utf-8') as f:
                        template_data = json.load(f)
                        template_data["metadata"] = template_info
                        template_data["metadata"]["source_type"] = "mock_template"
                        self.templates.append(template_data)

        # Load FDA templates from index.json
        fda_index_file = templates_dir / "index.json"
        if fda_index_file.exists():
            with open(fda_index_file, 'r', encoding='utf-8') as f:
                fda_index_data = json.load(f)

            template_list = fda_index_data.get("templates", [])
            for template_info in template_list:
                template_path = templates_dir / template_info["path"].replace("\\", "/")
                if template_path.exists():
                    with open(template_path, 'r', encoding='utf-8') as f:
                        template_data = json.load(f)
                        template_data["metadata"] = template_info
                        template_data["metadata"]["source_type"] = "fda_template"
                        self.templates.append(template_data)

        logger.info(f"Loaded {len(self.templates)} templates (mock + FDA)")
    
    def _create_template_texts(self):
        """Create text representations of templates for embedding"""
        self.template_texts = []
        
        for template in self.templates:
            text_parts = []
            
            # Add metadata
            metadata = template.get("metadata", {})
            if "title" in metadata:
                text_parts.append(f"Title: {metadata['title']}")
            if "description" in metadata:
                text_parts.append(f"Description: {metadata['description']}")
            if "category" in metadata:
                text_parts.append(f"Category: {metadata['category']}")
            if "key_variables" in metadata:
                variables = ", ".join(metadata["key_variables"])
                text_parts.append(f"Variables: {variables}")
            
            # Add template structure
            if "title" in template:
                text_parts.append(f"Template: {template['title']}")
            if "columns" in template:
                col_names = [col.get("name", "") for col in template["columns"]]
                text_parts.append(f"Columns: {', '.join(col_names[:5])}")  # Limit to first 5
            
            template_text = " | ".join(text_parts)
            self.template_texts.append(template_text)
    
    def _generate_embeddings(self) -> np.ndarray:
        """Generate embeddings for all template texts"""
        normalize = self.config["vector_rag_settings"]["normalize_embeddings"]
        embeddings = self.model.encode(self.template_texts, normalize_embeddings=normalize)
        return embeddings.astype(np.float32)
    
    def _build_faiss_index(self, embeddings: np.ndarray):
        """Build FAISS index from embeddings"""
        dimension = embeddings.shape[1]
        
        # Use IndexFlatIP for cosine similarity (with normalized vectors)
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)
        
        logger.info(f"Built FAISS index with {self.index.ntotal} vectors")
    
    def _save_index(self):
        """Save FAISS index and templates to disk"""
        try:
            # Create directory
            Path("data/vector_db").mkdir(parents=True, exist_ok=True)
            
            # Save FAISS index
            faiss.write_index(self.index, "data/vector_db/faiss_index.bin")
            
            # Save templates and texts
            with open("data/vector_db/templates.pkl", 'wb') as f:
                pickle.dump({
                    'templates': self.templates,
                    'template_texts': self.template_texts
                }, f)
            
            logger.info("✅ Saved vector index and templates")
        except Exception as e:
            logger.error(f"Failed to save index: {e}")
    
    def retrieve_context(self, query: str, top_k: int = None) -> str:
        """Retrieve relevant context using vector similarity"""
        if top_k is None:
            top_k = self.config["retrieval_settings"]["top_k"]
        
        if not self.index or not self.templates:
            return self._fallback_context()
        
        try:
            # Generate query embedding
            normalize = self.config["vector_rag_settings"]["normalize_embeddings"]
            query_embedding = self.model.encode([query], normalize_embeddings=normalize)
            
            # Search FAISS index
            similarities, indices = self.index.search(query_embedding.astype(np.float32), top_k)
            
            # Format context
            return self._format_context(query, similarities[0], indices[0])
            
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return self._fallback_context()
    
    def _format_context(self, query: str, similarities: np.ndarray, indices: np.ndarray) -> str:
        """Format retrieved templates into context string"""
        context_parts = [f"VECTOR RAG CONTEXT (Query: {query})"]
        
        for i, (similarity, idx) in enumerate(zip(similarities, indices)):
            if idx >= len(self.templates):
                continue
                
            template = self.templates[idx]
            metadata = template.get("metadata", {})
            
            title = metadata.get("title", f"Template {idx}")
            category = metadata.get("category", "Unknown")
            
            context_parts.append(f"\n{i+1}. {title} (similarity: {similarity:.3f})")
            context_parts.append(f"   Category: {category}")
            
            # Add key information
            if "key_variables" in metadata:
                variables = ", ".join(metadata["key_variables"][:3])
                context_parts.append(f"   Key variables: {variables}")
            
            if "columns" in template:
                col_count = len(template["columns"])
                context_parts.append(f"   Structure: {col_count} columns")
        
        return "\n".join(context_parts)
    
    def _fallback_context(self) -> str:
        """Fallback context when vector search fails"""
        return """
FALLBACK CONTEXT (Vector RAG unavailable):
- Follow CDISC ADaM standards for variable naming
- Include appropriate footnotes and data source information
- Use consistent formatting across all tables
- Ensure FDA compliance for regulatory submissions
"""
    
    def get_template_context(self, query: str, template_id: str) -> str:
        """Get template-specific context (alias for retrieve_context)"""
        return self.retrieve_context(query)
    
    def search_by_type(self, table_type: str, query: str = "", limit: int = 3) -> str:
        """Search templates by type"""
        combined_query = f"type:{table_type} {query}".strip()
        return self.retrieve_context(combined_query, top_k=limit)
    
    def search_by_keywords(self, keywords: List[str], top_k: int = 3) -> str:
        """Search templates by keywords"""
        query = " ".join(keywords)
        return self.retrieve_context(query, top_k=top_k)
