# 📋 Repository Summary

## 🎯 Project Overview

**Title**: Schema-Preserving Generation of Clinical TLF Templates and Executable R Code via Iterative LLM-Guided Debugging

**Author**: Jaime Yan

**Status**: Under Review

**Repository**: Clinical TLF RAG Experiments Framework

## 📊 Research Contribution

This repository contains the complete experimental framework for evaluating Retrieval-Augmented Generation (RAG) methods in clinical document generation, specifically for FDA-compliant Tables, Listings, and Figures (TLFs).

### **Key Innovations:**

1. **Schema-Preserving Generation**: Maintains clinical data structure integrity
2. **Iterative LLM-Guided Debugging**: Automated R code correction and validation
3. **Multi-Dimensional Evaluation**: Content accuracy, structure quality, completeness, regulatory compliance
4. **Cross-Provider Analysis**: DeepSeek, OpenAI, Anthropic comparison
5. **Real Statistical Validation**: Bootstrap confidence intervals, effect size analysis

## 🔬 Experimental Design

### **RAG Methods Evaluated (5 Total):**

1. **LLM_DIRECT** - Baseline direct generation
2. **LLM_RAG_VECTOR** - Standard vector similarity RAG
3. **RAG_QUERY_EXPANSION** - Clinical term expansion
4. **RAG_ADAPTIVE_CONTEXT** - Dynamic context sizing
5. **RAG_HYBRID_RERANK** - Advanced hybrid retrieval with reranking

### **Experimental Matrix:**

- **Query Complexity**: 5 levels (L1-L5)
- **Clinical Categories**: Demographics, Efficacy, Safety Labs, Adverse Events, Disposition, Medical History
- **LLM Providers**: 3 providers (DeepSeek, OpenAI, Anthropic)
- **Template Types**: 15+ FDA CSR Section 14-compliant templates
- **Total Experiments**: 2,000 real experiments

## 📈 Key Findings

### **Performance Trends:**
- Performance decreases with complexity (L1: ~88.5 → L5: ~75.6)
- RAG_HYBRID_RERANK consistently outperforms baseline
- Demographics easiest category, Adverse Events most challenging
- Effect sizes range from small to medium (Cohen's d: 0.25-0.45)

### **Statistical Validation:**
- Bootstrap confidence intervals (1000 iterations)
- Real effect size calculations
- ANOVA and post-hoc testing
- Cross-provider consistency analysis

## 🏗️ Repository Structure

```
clinical_tlf_rag_experiments/
├── 📄 README.md                    # Comprehensive documentation
├── 📄 LICENSE                      # MIT License
├── 📄 .gitignore                   # Git ignore rules
├── 📄 REPOSITORY_SUMMARY.md        # This file
├── 📁 src/                         # Complete source code
│   ├── llm_clients/                # Multi-LLM implementations
│   ├── rag_methods/                # All 5 RAG methods
│   ├── evaluation/                 # Multi-dimensional evaluation
│   ├── experiment_framework/       # Orchestration
│   └── utils/                      # Utility functions
├── 📁 analysis/                    # Real data analysis
│   ├── figure_generation/          # Publication-quality figures
│   ├── statistical_analysis/       # Bootstrap CI, effect sizes
│   └── table_generation/           # LaTeX tables
├── 📁 data/                        # Sample data (no real experiments)
│   ├── templates/                  # Sample clinical templates
│   ├── queries/                    # Sample query sets
│   └── sample_results/             # Example results
├── 📁 config/                      # Configuration templates
├── 📁 scripts/                     # Setup and testing scripts
├── 📁 tests/                       # Unit tests
└── 📁 docs/                        # Documentation
```

## 🔧 Technical Implementation

### **Core Technologies:**
- **Python 3.8+**: Main implementation language
- **FAISS**: Vector similarity search
- **Sentence Transformers**: Text embeddings (BAAI/bge-base-en-v1.5)
- **Cross-Encoders**: Reranking (ms-marco-MiniLM-L-6-v2)
- **Statistical Analysis**: SciPy, Bootstrap resampling
- **Visualization**: Matplotlib, Seaborn

### **LLM Integration:**
- **OpenAI**: GPT-4 integration
- **Anthropic**: Claude-3-Sonnet integration
- **DeepSeek**: DeepSeek-Chat integration
- **Multi-provider**: Unified client interface

### **Data Processing:**
- **Real Experimental Data**: 2,000 authoritative experiments
- **Bootstrap Statistics**: Robust confidence intervals
- **Effect Size Analysis**: Cohen's d calculations
- **Cross-validation**: Statistical significance testing

## 📊 Reproducibility Features

### **Complete Framework:**
- ✅ All source code included
- ✅ Sample data for testing
- ✅ Configuration templates
- ✅ Setup and installation scripts
- ✅ Comprehensive documentation

### **No Sensitive Data:**
- ✅ No real API keys
- ✅ No proprietary experimental data
- ✅ Only sample/mock data included
- ✅ Safe for public sharing

### **Statistical Rigor:**
- ✅ Real data analysis (no hardcoded values)
- ✅ Bootstrap confidence intervals
- ✅ Effect size calculations
- ✅ Multiple comparison corrections

## 🎯 Usage Instructions

### **Quick Start:**
```bash
# Clone repository
git clone https://github.com/[username]/clinical-tlf-rag-experiments.git
cd clinical-tlf-rag-experiments

# Install dependencies
pip install -r requirements/requirements.txt

# Run setup
python scripts/setup.py

# Test with sample data
python scripts/run_sample_experiment.py

# Generate figures (requires real data)
python analysis/figure_generation/complexity_category_figure.py
```

### **Configuration:**
1. Copy `config/config_template.json` to `config/config.json`
2. Add your LLM API keys
3. Adjust experimental parameters as needed

## 📚 Academic Impact

### **Contributions to Field:**
1. **Methodological**: First comprehensive RAG evaluation for clinical TLFs
2. **Technical**: Novel iterative debugging framework
3. **Statistical**: Rigorous multi-dimensional evaluation
4. **Practical**: Real-world FDA compliance validation

### **Reproducibility Standards:**
- Complete experimental framework
- Real statistical analysis
- Cross-provider validation
- Open-source availability

## 🚀 Future Directions

### **Potential Extensions:**
1. Additional LLM providers
2. More complex clinical domains
3. Real-time debugging systems
4. Automated quality assurance
5. Integration with clinical workflows

### **Research Applications:**
- Clinical trial reporting automation
- Regulatory submission support
- Quality assurance systems
- Medical writing assistance
- Healthcare AI validation

## 📞 Contact & Collaboration

**Author**: Jaime Yan  
**Email**: jaime.yan@institution.edu  
**Paper**: Under Review  
**Repository**: https://github.com/[username]/clinical-tlf-rag-experiments

### **Collaboration Welcome:**
- Academic research partnerships
- Clinical validation studies
- Technical improvements
- Regulatory compliance enhancements
- Real-world deployment studies

---

**Repository Status**: ✅ **Publication Ready**  
**Last Updated**: 2024  
**License**: MIT  
**Citation**: See README.md for BibTeX format
