#!/usr/bin/env python3
"""
Multi-LLM RAG Experiment Runner
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

# Import our modules
from llm_clients.multi_llm_client import MultiLLMClient
from vector_rag.vector_rag_system import VectorRAGSystem

try:
    from vector_rag.advanced_rag_system import AdvancedRAGSystem
    ADVANCED_RAG_AVAILABLE = True
except ImportError:
    ADVANCED_RAG_AVAILABLE = False
    AdvancedRAGSystem = None

logger = logging.getLogger(__name__)

class ExperimentRunner:
    """Main experiment orchestrator for multi-LLM RAG comparison"""

    def __init__(self, config_path: str = "config/optimized_experiment_config.json", init_vector_rag: bool = True, init_advanced_rag: bool = True):
        """Initialize experiment runner"""
        self.config = self._load_config(config_path)
        self.llm_client = MultiLLMClient()
        self.vector_rag = VectorRAGSystem() if init_vector_rag else None

        # Initialize session tracking for intermediate results
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_count = 0
        self.batch_size = self.config.get("experiment_settings", {}).get("batch_size", 10)
        self.current_batch_results = []

        # Initialize advanced RAG if available
        if ADVANCED_RAG_AVAILABLE and init_advanced_rag:
            try:
                self.advanced_rag = AdvancedRAGSystem()
                logger.info("Advanced RAG system initialized")
            except Exception as e:
                logger.warning(f"Advanced RAG initialization failed: {e}")
                self.advanced_rag = None
        else:
            self.advanced_rag = None
            if not ADVANCED_RAG_AVAILABLE:
                logger.warning("Advanced RAG not available")

        # Create results directories
        self._setup_results_directories()

        logger.info(f"Experiment runner initialized (Session: {self.session_id})")

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load experiment configuration"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return {}

    def _setup_results_directories(self):
        """Create results directory structure with session tracking"""
        base_path = Path(self.config.get("output_settings", {}).get("results_base_path", "results"))

        # Create session-specific directory
        self.session_dir = base_path / f"experiment_session_{self.session_id}"
        self.session_dir.mkdir(parents=True, exist_ok=True)

        # Create provider-specific directories within session
        for provider in self.llm_client.get_available_providers():
            provider_dir = self.session_dir / provider
            provider_dir.mkdir(parents=True, exist_ok=True)

        # Create analysis and intermediate directories
        (self.session_dir / "analysis").mkdir(parents=True, exist_ok=True)
        (self.session_dir / "intermediate").mkdir(parents=True, exist_ok=True)

        # Also create legacy structure for compatibility
        for provider in self.llm_client.get_available_providers():
            legacy_dir = base_path / provider
            legacy_dir.mkdir(parents=True, exist_ok=True)
        (base_path / "analysis").mkdir(parents=True, exist_ok=True)

    def _get_methods(self) -> Dict[str, Any]:
        """Return methods configuration supporting both 'rag_methods' and 'methods' keys"""
        methods = self.config.get("rag_methods")
        if isinstance(methods, dict) and methods:
            return methods
        return self.config.get("methods", {})

    def run_all_experiments(self):
        """Run experiments for all available LLM providers"""
        logger.info("Starting multi-LLM RAG experiments")

        providers = self.llm_client.get_available_providers()
        total_experiments = 0

        for provider in providers:
            logger.info(f"\n=== Running experiments for {provider.upper()} ===")
            provider_results = self.run_provider_experiments(provider)

            if provider_results:
                self._save_provider_results(provider, provider_results)
                total_experiments += len(provider_results)
                logger.info(f"Completed {len(provider_results)} experiments for {provider}")
            else:
                logger.error(f"No results for {provider}")

        logger.info(f"All experiments completed! Total: {total_experiments}")

        # Generate comparative analysis
        self._generate_comparative_analysis()

    def run_provider_experiments(self, provider: str) -> List[Dict[str, Any]]:
        """Run all experiments for a specific provider"""
        if not self.llm_client.is_provider_available(provider):
            logger.error(f"Provider {provider} not available")
            return []

        # Load queries (templates loaded automatically via ground truth)
        queries = self._load_queries()

        if not queries:
            logger.error("No queries found")
            return []

        results = []
        methods = self._get_methods()

        for method_name, method_config in methods.items():
            if not method_config.get("enabled", True):
                continue

            logger.info(f"Running {method_name} experiments...")

            # Run experiments for this method
            method_results = self._run_method_experiments(provider, method_name, queries)
            results.extend(method_results)

            # Add small delay between methods to respect rate limits
            time.sleep(1.0)

        return results

    def _run_method_experiments(self, provider: str, method_name: str, queries: List[Dict]) -> List[Dict[str, Any]]:
        """Run experiments for a specific method with given queries"""
        results = []
        total = len(queries)
        completed = 0

        logger.info(f"Running {method_name} experiments: {total} total")

        for query in queries:
            try:
                result = self._run_single_experiment(provider, method_name, query)

                if result:
                    results.append(result)
                    self.experiment_count += 1

                completed += 1

                # Progress logging
                if completed % 10 == 0:
                    logger.info(f"{method_name} progress: {completed}/{total} ({completed/total*100:.1f}%)")

                # Save intermediate results
                if completed % self.batch_size == 0:
                    self.current_batch_results.extend(results[-self.batch_size:] if len(results) >= self.batch_size else results)
                    self._save_intermediate_results(provider)
                    self.current_batch_results.clear()

            except Exception as e:
                logger.error(f"Experiment failed for {method_name}: {e}")
                continue

        logger.info(f"Completed {method_name}: {len(results)} successful experiments")
        return results

    def _run_single_experiment(self, provider: str, method_name: str,
                              query_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Run a single experiment with proper ground truth loading"""

        try:
            # Load ground truth template
            ground_truth = self._load_ground_truth_template(query_data)

            # Generate prompt based on method
            prompt = self._generate_prompt(method_name, query_data)

            # Generate response
            start_time = time.time()
            response = self.llm_client.generate_response(provider, prompt)
            processing_time = time.time() - start_time

            if not response.success:
                logger.error(f"LLM call failed: {response.error_message}")
                return None

            # Evaluate response with ground truth
            evaluation_scores = self._evaluate_response(
                generated_content=response.content,
                ground_truth=ground_truth,
                template_metadata=query_data["table_info"]
            )

            # Generate unique experiment ID
            table_id = query_data['table_info']['table_id']
            query_level = query_data['query_level']
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            # Return complete experiment result
            return {
                "experiment_id": f"{provider}_{method_name}_{table_id}_{query_level}_{timestamp}",
                "query_metadata": query_data["table_info"],
                "query_level": query_level,
                "complexity_level": query_data["complexity_level"],
                "method": method_name,
                "provider": provider,
                "generated_template": response.content,
                "ground_truth_template": ground_truth,
                "evaluation_scores": evaluation_scores,
                "overall_score": evaluation_scores.get("overall_score"),
                "token_usage": response.usage,
                "model": response.model,
                "processing_time": processing_time,
                "timestamp": datetime.now().isoformat(),
                "success": True
            }

        except Exception as e:
            logger.error(f"Experiment failed: {e}")
            return None

    def _get_method_config(self, method_name: str) -> Dict[str, Any]:
        """Get method configuration from config file - NO HARDCODING"""
        methods = self._get_methods()
        if method_name in methods:
            return methods[method_name]

        # Fallback only if method not found in config
        logger.warning(f"Method {method_name} not found in config, using fallback")
        return {"use_rag": False, "description": f"Unknown method: {method_name}"}

    def _generate_prompt(self, method_name: str, query_data: Dict[str, Any]) -> str:
        """Generate prompt based on method configuration - EMBEDDING-BASED RAG ONLY"""

        # Get method configuration
        method_config = self._get_method_config(method_name)

        base_prompt = f"""
Generate a FDA CSR-compliant clinical trial table template based on this query:

Query: {query_data['query']}
Complexity Level: {query_data['complexity_level']}
Table ID: {query_data['table_info']['table_id']}
Category: {query_data['table_info']['category']}
Data Source: {query_data['table_info']['data_source']}
Population: {query_data['table_info']['population']}
"""

        # Add RAG context if method uses RAG - EMBEDDING-BASED ONLY
        if method_config.get("use_rag", False):
            rag_context = ""
            rag_type = method_config.get("rag_type", "")

            if rag_type == "vector":
                # Standard vector RAG
                if self.vector_rag:
                    rag_context = self.vector_rag.retrieve_context(query_data['query'])
                else:
                    logger.warning("Vector RAG requested but not initialized; proceeding without RAG context")
            elif rag_type == "query_expansion" and self.advanced_rag:
                # Query expansion
                rag_context = self.advanced_rag.retrieve_context_query_expansion(query_data['query'])
            elif rag_type == "adaptive" and self.advanced_rag:
                # Adaptive context with relevance threshold
                rag_context = self.advanced_rag.retrieve_context_adaptive(query_data['query'], 0.7)
            elif rag_type == "hybrid" and self.advanced_rag:
                # Hybrid reranking
                rag_context = self.advanced_rag.retrieve_context_hybrid_rerank(query_data['query'])

            if rag_context:
                base_prompt += f"\n\nRelevant FDA Template Context:\n{rag_context}\n"

        base_prompt += "\n\nGenerate a complete, FDA-compliant table template in JSON format."

        return base_prompt

    def _load_ground_truth_template(self, query_data: Dict[str, Any]) -> Dict[str, Any]:
        """Load ground truth template for evaluation"""
        table_info = query_data["table_info"]
        template_file = table_info["mock_template_file"]
        template_path = Path("data/templates") / template_file

        if not template_path.exists():
            raise FileNotFoundError(f"Ground truth template not found: {template_path}")

        with open(template_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _evaluate_response(self, generated_content: str, ground_truth: Dict[str, Any],
                          template_metadata: Dict[str, Any]) -> Dict[str, float]:
        """Evaluate and return normalized scores (0–100) including overall_score using configured weights"""
        try:
            # Use the single optimized evaluator (4-dimensional evaluation as per README)
            from evaluation.optimized_template_evaluator import OptimizedTemplateEvaluator
            evaluator = OptimizedTemplateEvaluator(llm_client=self.llm_client, config=self.config)

            evaluation_result = evaluator.evaluate_template(
                generated_content=generated_content,
                ground_truth=ground_truth,
                template_metadata=template_metadata
            )

            if not evaluation_result.success:
                logger.error(f"CRITICAL: Template evaluation failed: {evaluation_result.error_message}")
                logger.error("CANNOT PROCEED WITH EXPERIMENTS - FIX EVALUATION SYSTEM FIRST")
                raise Exception(f"Template evaluation failed: {evaluation_result.error_message}")

            scores = dict(evaluation_result.scores)

            # Normalize scales to 0–100 if needed
            max_score = max(scores.values()) if scores else 0
            if max_score <= 1.0:
                scores = {k: float(v) * 100.0 for k, v in scores.items()}

            # Determine weights: prefer config weights if available
            weights_cfg = self.config.get("evaluation_settings", {}).get("evaluation_criteria", {})
            weights: Dict[str, float] = {}
            if isinstance(weights_cfg, dict) and weights_cfg:
                for k, v in weights_cfg.items():
                    try:
                        weights[k] = float(v.get("weight", 0))
                    except Exception:
                        continue

            # If no weights from config, fall back to evaluator's criteria if present
            if not weights and hasattr(evaluator, "evaluation_criteria"):
                try:
                    weights = {k: float(v.get("weight", 0)) for k, v in getattr(evaluator, "evaluation_criteria", {}).items()}
                except Exception:
                    weights = {}

            # If still no weights, use equal weights over available dimensions
            if not weights:
                dims = list(scores.keys())
                if dims:
                    equal = 1.0 / len(dims)
                    weights = {k: equal for k in dims}

            # Compute weighted overall score
            overall_score = 0.0
            total_w = 0.0
            for k, w in weights.items():
                if k in scores:
                    overall_score += scores[k] * w
                    total_w += w
            if total_w > 0:
                overall_score = overall_score / total_w

            scores["overall_score"] = overall_score
            return scores

        except Exception as e:
            logger.error(f"Evaluation exception: {e}")
            raise

        except Exception as e:
            logger.error(f"CRITICAL: Evaluation system failure: {e}")
            logger.error("CANNOT PROCEED WITH EXPERIMENTS - FIX EVALUATION SYSTEM FIRST")
            raise Exception(f"Evaluation system failure: {e}")



    def _load_queries(self) -> List[Dict[str, Any]]:
        """Load experiment queries"""
        queries_path = Path("data/queries")
        queries = []

        # Load all query files
        for query_file in queries_path.glob("*.json"):
            if query_file.name in ["README.md", "generate_all_queries.py", "query_design_framework.json", "query_sets_index.json"]:
                continue

            try:
                with open(query_file, 'r', encoding='utf-8') as f:
                    query_data = json.load(f)

                    # Handle nested query structure
                    if "queries" in query_data and "table_info" in query_data:
                        table_info = query_data["table_info"]
                        for query_level, query_details in query_data["queries"].items():
                            query_item = {
                                "table_info": table_info,
                                "query_level": query_level,
                                "query": query_details["query"],
                                "complexity_level": query_details["complexity_level"]
                            }
                            queries.append(query_item)
                    elif isinstance(query_data, list):
                        queries.extend(query_data)
                    else:
                        queries.append(query_data)
            except Exception as e:
                logger.error(f"Failed to load queries from {query_file}: {e}")

        logger.info(f"Loaded {len(queries)} queries")
        return queries



    def _save_intermediate_results(self, provider: str):
        """Save intermediate results for monitoring and recovery"""
        if not self.current_batch_results:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        intermediate_file = self.session_dir / "intermediate" / f"{provider}_intermediate_{self.experiment_count}_{timestamp}.json"

        # Prepare intermediate data with metadata
        intermediate_data = {
            "session_id": self.session_id,
            "provider": provider,
            "experiment_count": self.experiment_count,
            "batch_size": len(self.current_batch_results),
            "timestamp": datetime.now().isoformat(),
            "progress": {
                "completed_experiments": self.experiment_count,
                "current_batch_start": self.experiment_count - len(self.current_batch_results) + 1,
                "current_batch_end": self.experiment_count
            },
            "results": self.current_batch_results.copy()
        }

        try:
            with open(intermediate_file, 'w', encoding='utf-8') as f:
                json.dump(intermediate_data, f, indent=2, ensure_ascii=False)

            logger.info(f"Saved intermediate results: {len(self.current_batch_results)} experiments to {intermediate_file.name}")

            # Clear current batch
            self.current_batch_results.clear()

            # Also save a progress summary
            self._save_progress_summary(provider)

        except Exception as e:
            logger.error(f"Failed to save intermediate results: {e}")

    def _save_progress_summary(self, provider: str):
        """Save a progress summary for easy monitoring"""
        summary_file = self.session_dir / f"{provider}_progress_summary.json"

        summary = {
            "session_id": self.session_id,
            "provider": provider,
            "last_updated": datetime.now().isoformat(),
            "total_experiments_completed": self.experiment_count,
            "batch_size": self.batch_size,
            "batches_completed": self.experiment_count // self.batch_size,
            "experiments_in_current_batch": self.experiment_count % self.batch_size,
            "session_start_time": self.session_id,
            "estimated_total_experiments": self._estimate_total_experiments()
        }

        try:
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save progress summary: {e}")

    def _estimate_total_experiments(self) -> int:
        """Estimate total number of experiments"""
        try:
            methods = self._get_methods()
            enabled_methods = sum(1 for config in methods.values() if config.get("enabled", True))

            # This is a rough estimate - actual count depends on loaded queries/templates
            queries_estimate = 75  # Based on current query structure
            templates_estimate = 30  # Based on current template count

            return enabled_methods * queries_estimate * templates_estimate
        except:
            return 0

    def load_intermediate_results(self, session_id: str = None) -> Dict[str, List[Dict[str, Any]]]:
        """Load intermediate results from a previous session for analysis or resumption"""
        if session_id is None:
            session_id = self.session_id

        session_dir = Path("results") / f"experiment_session_{session_id}"
        intermediate_dir = session_dir / "intermediate"

        if not intermediate_dir.exists():
            logger.warning(f"No intermediate results found for session {session_id}")
            return {}

        all_intermediate_results = {}

        for intermediate_file in intermediate_dir.glob("*.json"):
            try:
                with open(intermediate_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                provider = data.get("provider", "unknown")
                if provider not in all_intermediate_results:
                    all_intermediate_results[provider] = []

                all_intermediate_results[provider].extend(data.get("results", []))

            except Exception as e:
                logger.error(f"Failed to load intermediate file {intermediate_file}: {e}")

        total_loaded = sum(len(results) for results in all_intermediate_results.values())
        logger.info(f"Loaded {total_loaded} intermediate results from session {session_id}")

        return all_intermediate_results

    def get_session_progress(self, session_id: str = None) -> Dict[str, Any]:
        """Get progress information for a session"""
        if session_id is None:
            session_id = self.session_id

        session_dir = Path("results") / f"experiment_session_{session_id}"

        progress_info = {
            "session_id": session_id,
            "session_exists": session_dir.exists(),
            "providers": {},
            "total_experiments": 0
        }

        if not session_dir.exists():
            return progress_info

        # Check for progress summaries
        for summary_file in session_dir.glob("*_progress_summary.json"):
            try:
                with open(summary_file, 'r', encoding='utf-8') as f:
                    summary = json.load(f)
                    provider = summary.get("provider", "unknown")
                    progress_info["providers"][provider] = summary
                    progress_info["total_experiments"] += summary.get("total_experiments_completed", 0)
            except Exception as e:
                logger.error(f"Failed to load progress summary {summary_file}: {e}")

        return progress_info

    def _save_provider_results(self, provider: str, results: List[Dict[str, Any]]):
        """Save final results for a specific provider"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save to session directory
        session_results_file = self.session_dir / provider / f"final_results_{timestamp}.json"

        # Also save to legacy directory for compatibility
        legacy_results_file = Path(f"results/{provider}/experiment_results_{timestamp}.json")

        # Save any remaining intermediate results first
        if self.current_batch_results:
            self._save_intermediate_results(provider)

        # Prepare final results with metadata
        final_data = {
            "session_id": self.session_id,
            "provider": provider,
            "total_experiments": len(results),
            "completion_timestamp": datetime.now().isoformat(),
            "session_summary": {
                "total_batches_saved": self.experiment_count // self.batch_size,
                "final_batch_size": len(self.current_batch_results),
                "experiment_count": self.experiment_count
            },
            "results": results
        }

        try:
            # Save to session directory
            with open(session_results_file, 'w', encoding='utf-8') as f:
                json.dump(final_data, f, indent=2, ensure_ascii=False)

            # Save to legacy directory (just results for compatibility)
            with open(legacy_results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            logger.info(f"Saved {len(results)} final results to {session_results_file.name}")
            logger.info(f"Saved {len(results)} results to legacy location: {legacy_results_file}")

        except Exception as e:
            logger.error(f"Failed to save results: {e}")

    def _generate_comparative_analysis(self):
        """Generate cross-provider comparative analysis"""
        logger.info("Generating comparative analysis...")

        # Load all provider results
        all_results = {}
        results_dir = Path("results")

        for provider_dir in results_dir.iterdir():
            if provider_dir.is_dir() and provider_dir.name != "analysis":
                provider_results = []
                for result_file in provider_dir.glob("*.json"):
                    try:
                        with open(result_file, 'r', encoding='utf-8') as f:
                            provider_results.extend(json.load(f))
                    except Exception as e:
                        logger.error(f"Failed to load {result_file}: {e}")

                if provider_results:
                    all_results[provider_dir.name] = provider_results

        # Generate analysis
        analysis = self._analyze_cross_provider_results(all_results)

        # Save analysis
        analysis_file = results_dir / "analysis" / f"comparative_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(analysis_file, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)

        logger.info(f"Comparative analysis saved to {analysis_file}")

    def _analyze_cross_provider_results(self, all_results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Analyze results across providers"""
        analysis = {
            "summary": {
                "total_providers": len(all_results),
                "total_experiments": sum(len(results) for results in all_results.values()),
                "providers": list(all_results.keys())
            },
            "provider_performance": {},
            "method_comparison": {},
            "cross_provider_insights": []
        }

        # Analyze each provider
        for provider, results in all_results.items():
            if not results:
                continue

            # Calculate average metrics
            def _get_overall(r: Dict[str, Any]) -> float:
                if isinstance(r.get("overall_score"), (int, float)):
                    return float(r["overall_score"])
                scores = r.get("evaluation_scores")
                if isinstance(scores, dict):
                    if isinstance(scores.get("overall_score"), (int, float)):
                        return float(scores["overall_score"])
                    # fallback: simple average over numeric dimensions
                    numeric = [float(v) for v in scores.values() if isinstance(v, (int, float))]
                    return sum(numeric) / len(numeric) if numeric else 0.0
                return 0.0

            avg_quality = sum(_get_overall(r) for r in results) / len(results)
            avg_processing_time = sum(r.get("processing_time", 0) for r in results) / len(results)

            analysis["provider_performance"][provider] = {
                "total_experiments": len(results),
                "average_quality": avg_quality,
                "average_processing_time": avg_processing_time,
                "success_rate": sum(1 for r in results if r.get("success")) / len(results)
            }

        return analysis

if __name__ == "__main__":

    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    print("STARTING DEEPSEEK EXPERIMENT")
    print("=" * 50)

    # Run experiments
    runner = ExperimentRunner()
    print(f"Session ID: {runner.session_id}")

    results = runner.run_all_experiments()

    total_results = sum(len(r) for r in results.values())
    print(f"EXPERIMENT COMPLETED: {total_results} results")
    print(f"Session: {runner.session_id}")
