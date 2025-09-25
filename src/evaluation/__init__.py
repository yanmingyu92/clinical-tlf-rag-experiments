# Evaluation module for clean multi-LLM template generation experiments

# Available evaluators:
# - OptimizedTemplateEvaluator: 4-dimensional template evaluator (Content, Structure, Completeness, Regulatory)

from .optimized_template_evaluator import OptimizedTemplateEvaluator

__all__ = ['OptimizedTemplateEvaluator']
