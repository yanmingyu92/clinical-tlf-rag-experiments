# Clinical TLF RAG Experiments

**Schema-Preserving Generation of Clinical TLF Templates and Executable R Code via Iterative LLM-Guided Debugging**

*A Comprehensive Framework for Evaluating RAG Methods in Clinical Document Generation*

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Overview

This repository contains the complete experimental framework for evaluating Retrieval-Augmented Generation (RAG) methods in clinical document generation, specifically for FDA-compliant Tables, Listings, and Figures (TLFs). The framework supports comprehensive statistical analysis across multiple LLM providers and RAG approaches.

## 📊 Experimental Design

### **Target Analyses Supported:**

1. **Query Complexity Performance Analysis**
   - Performance across 5 complexity levels (1-5) for each method
   - Statistical significance testing and trend analysis
   - Bootstrap confidence intervals

2. **Method Comparison Analysis**
   - Performance comparison across 5 RAG methods
   - ANOVA, t-tests, and effect size calculations
   - Pairwise comparisons with multiple comparison corrections

3. **LLM Provider Comparison**
   - Cross-provider analysis (DeepSeek, OpenAI, Anthropic)
   - Provider-method interaction analysis
   - Statistical significance testing

4. **Multi-Dimensional Evaluation**
   - Content Accuracy (clinical correctness)
   - Structure Quality (table formatting)
   - Completeness (required elements)
   - Regulatory Compliance (FDA standards)

### **Experimental Matrix:**

| Dimension | Levels | Description |
|-----------|--------|-------------|
| **Query Complexity** | 5 levels (1-5) | Simple to complex clinical queries |
| **RAG Methods** | 5 methods | LLM_DIRECT, LLM_RAG_VECTOR, RAG_QUERY_EXPANSION, RAG_ADAPTIVE_CONTEXT, RAG_HYBRID_RERANK |
| **LLM Providers** | 3 providers | DeepSeek, OpenAI, Anthropic |
| **Template Types** | 15+ types | FDA CSR Section 14-compliant templates |
| **Evaluation Dimensions** | 4 categories | Multi-dimensional quality assessment |

## 🏗️ Repository Structure

```
clinical_tlf_rag_experiments/
├── src/                          # Core source code
│   ├── llm_clients/             # Multi-LLM client implementations
│   ├── rag_methods/             # RAG method implementations
│   ├── evaluation/              # Multi-dimensional evaluation system
│   └── experiment_framework/    # Experiment orchestration
├── data/                        # Sample data and templates
│   ├── templates/               # Sample clinical templates
│   ├── queries/                 # Sample query sets
│   └── sample_results/          # Example experiment results
├── analysis/                    # Analysis and visualization
│   ├── statistical_analysis/    # Statistical analysis scripts
│   ├── figure_generation/       # Publication-quality figure generation
│   └── table_generation/        # LaTeX table generation
├── config/                      # Configuration files
├── scripts/                     # Utility and setup scripts
├── tests/                       # Unit tests
├── docs/                        # Documentation
└── requirements/                # Dependencies
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/your-username/clinical_tlf_rag_experiments.git
cd clinical_tlf_rag_experiments

# Install dependencies
pip install -r requirements/requirements.txt
```

### 2. Configuration

```bash
# Copy configuration template
cp config/config_template.json config/config.json

# Edit configuration with your API keys
nano config/config.json
```

### 3. Run Sample Experiment

```bash
# Run with sample data
python scripts/run_sample_experiment.py

# Generate analysis
python analysis/statistical_analysis/generate_scientific_analysis.py

# Create figures
python analysis/figure_generation/complexity_category_figure.py
```

## 🔬 RAG Methods Implemented

### 1. **LLM_DIRECT** (Baseline)
- Direct LLM generation without RAG
- Baseline for measuring RAG improvements

### 2. **LLM_RAG_VECTOR** (Standard Vector RAG)
- BAAI/bge-base-en-v1.5 embeddings
- FAISS similarity search
- Standard RAG performance benchmark

### 3. **RAG_QUERY_EXPANSION** (Domain-Enhanced)
- Clinical term expansion
- Domain knowledge integration
- Enhanced query processing

### 4. **RAG_ADAPTIVE_CONTEXT** (Quality-Aware)
- Relevance threshold filtering
- Dynamic context sizing
- Quality-controlled retrieval

### 5. **RAG_HYBRID_RERANK** (Advanced)
- Vector + keyword fusion
- Cross-encoder reranking
- State-of-the-art retrieval

## 📈 Statistical Analysis Features

### **Comprehensive Statistical Methods:**
- **ANOVA**: Method differences across evaluation categories
- **Post-hoc Tests**: Pairwise comparisons with corrections
- **Mixed-Effects Models**: Nested data structure analysis
- **Effect Size Estimation**: Cohen's d, eta-squared
- **Bootstrap Resampling**: Robust confidence intervals
- **Power Analysis**: Statistical power calculations

### **Visualization Capabilities:**
- **Line Plots**: Performance trends with confidence intervals
- **Heatmaps**: Method-category performance matrices
- **Box Plots**: Cross-provider comparisons
- **Bar Charts**: Effect sizes and statistical significance
- **Faceted Plots**: Multi-dimensional analysis

## 🎨 Publication-Quality Outputs

### **Figures Generated:**
- `fig_complexity_category_effects.pdf` - 6-panel complexity analysis
- `fig_method_ranking_consistency.pdf` - Method ranking with confidence intervals
- `fig_cross_provider_performance.pdf` - Cross-provider comparison
- `fig_paired_delta_by_category_facets.pdf` - Category-specific effects
- `fig_paired_delta_by_complexity_facets.pdf` - Complexity-specific effects

### **Tables Generated:**
- LaTeX tables with bootstrap 95% confidence intervals
- Method performance summaries
- Statistical significance tests
- Cross-provider comparisons

## ⚙️ Configuration

### **API Configuration:**
```json
{
  "llm_providers": {
    "openai": {
      "api_key": "YOUR_OPENAI_API_KEY",
      "model": "gpt-4",
      "max_tokens": 4000
    }
  }
}
```

### **Experiment Settings:**
```json
{
  "experiment_settings": {
    "methods": ["LLM_DIRECT", "RAG_HYBRID_RERANK"],
    "complexity_levels": [1, 2, 3, 4, 5],
    "statistical_significance_level": 0.05
  }
}
```

## 📚 Documentation

- **[Experiment Design](docs/experiment_design.md)** - Detailed experimental methodology
- **[RAG Methods](docs/rag_methods.md)** - Implementation details for each RAG approach
- **[Statistical Analysis](docs/statistical_analysis.md)** - Statistical methods and interpretations
- **[API Reference](docs/api_reference.md)** - Code documentation and examples

## 🧪 Testing

```bash
# Run unit tests
pytest tests/

# Run integration tests
pytest tests/integration/

# Run with coverage
pytest --cov=src tests/
```

## 📄 Citation

If you use this framework in your research, please cite:

```bibtex
@article{yan2024schema,
  title={Schema-Preserving Generation of Clinical TLF Templates and Executable R Code via Iterative LLM-Guided Debugging},
  author={Jaime Yan},
  journal={Under Review},
  year={2024}
}
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📞 Contact

- **Author**: Jaime Yan
- **Email**: jaime.yan@institution.edu
- **Institution**: Research Institution
- **Paper**: Schema-Preserving Generation of Clinical TLF Templates and Executable R Code via Iterative LLM-Guided Debugging (Under Review)

## 🙏 Acknowledgments

- FDA for clinical document standards
- OpenAI, Anthropic, and DeepSeek for LLM access
- Clinical domain experts for evaluation guidance
- Open-source community for foundational tools
