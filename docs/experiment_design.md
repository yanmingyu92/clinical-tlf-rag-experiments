# Experiment Design

## 🎯 Overview

This document describes the comprehensive experimental design for evaluating RAG methods in clinical document generation. The framework is designed to support rigorous statistical analysis across multiple dimensions.

## 📊 Experimental Matrix

### **Core Dimensions**

| Dimension | Levels | Description | Sample Size |
|-----------|--------|-------------|-------------|
| **Query Complexity** | 5 levels (1-5) | Simple to complex clinical queries | 15 queries per level |
| **RAG Methods** | 5 methods | Different retrieval approaches | All queries tested |
| **LLM Providers** | 3 providers | DeepSeek, OpenAI, Anthropic | Subset for comparison |
| **Template Types** | 15+ types | FDA CSR Section 14 templates | Balanced coverage |
| **Evaluation Dimensions** | 4 categories | Multi-dimensional quality assessment | All experiments |

### **Complexity Levels**

1. **Level 1 (Simple)**: Basic table requests
   - Single demographic table
   - Standard column structure
   - Minimal calculations

2. **Level 2 (Basic)**: Simple modifications
   - Basic filtering or grouping
   - Standard statistical summaries
   - Simple formatting requirements

3. **Level 3 (Moderate)**: Multi-column operations
   - Cross-tabulations
   - Multiple grouping variables
   - Conditional formatting

4. **Level 4 (Complex)**: Advanced calculations
   - Statistical tests
   - Confidence intervals
   - Complex derived variables

5. **Level 5 (Advanced)**: Multi-table integration
   - Cross-table references
   - Complex regulatory requirements
   - Advanced statistical modeling

## 🔬 RAG Methods

### **1. LLM_DIRECT (Baseline)**
- **Description**: Direct LLM generation without retrieval
- **Purpose**: Baseline for measuring RAG improvements
- **Implementation**: Standard prompt-based generation

### **2. LLM_RAG_VECTOR (Standard RAG)**
- **Description**: Vector similarity-based retrieval
- **Embeddings**: BAAI/bge-base-en-v1.5
- **Search**: FAISS similarity search
- **Context**: Top-k most similar templates

### **3. RAG_QUERY_EXPANSION (Enhanced)**
- **Description**: Query expansion with clinical terms
- **Enhancement**: Domain-specific term expansion
- **Knowledge**: Clinical terminology integration
- **Retrieval**: Expanded query vector search

### **4. RAG_ADAPTIVE_CONTEXT (Quality-Aware)**
- **Description**: Dynamic context sizing based on relevance
- **Filtering**: Relevance threshold filtering
- **Adaptation**: Context size based on query complexity
- **Quality**: Retrieval quality assessment

### **5. RAG_HYBRID_RERANK (Advanced)**
- **Description**: Hybrid retrieval with reranking
- **Fusion**: Vector + keyword search fusion
- **Reranking**: Cross-encoder reranking
- **Optimization**: Multi-stage retrieval pipeline

## 📏 Evaluation Framework

### **Multi-Dimensional Scoring**

Each generated TLF is evaluated across four dimensions:

1. **Content Accuracy (25%)**
   - Clinical correctness
   - Data interpretation accuracy
   - Medical terminology usage
   - Statistical accuracy

2. **Structure Quality (25%)**
   - Table formatting compliance
   - Column/row organization
   - Visual presentation
   - Regulatory structure adherence

3. **Completeness (25%)**
   - Required elements inclusion
   - Comprehensive data coverage
   - Missing information identification
   - Regulatory requirement fulfillment

4. **Regulatory Compliance (25%)**
   - FDA CSR Section 14 compliance
   - ICH E3 guideline adherence
   - Industry standard conformance
   - Audit trail requirements

### **Scoring Scale**

- **0-100 point scale** for each dimension
- **Overall score**: Weighted average of four dimensions
- **Quality thresholds**:
  - 90-100: Excellent (publication-ready)
  - 80-89: Good (minor revisions needed)
  - 70-79: Acceptable (moderate revisions needed)
  - 60-69: Poor (major revisions needed)
  - <60: Unacceptable (complete rework needed)

## 📈 Statistical Analysis Plan

### **Primary Analyses**

1. **Method Comparison**
   - One-way ANOVA across methods
   - Post-hoc pairwise comparisons (Tukey HSD)
   - Effect size calculations (Cohen's d, eta-squared)
   - Multiple comparison corrections (Bonferroni, FDR)

2. **Complexity Analysis**
   - Linear regression: performance vs complexity
   - Trend analysis across complexity levels
   - Method × complexity interaction effects
   - Correlation analysis

3. **Provider Comparison**
   - Two-way ANOVA: Provider × Method
   - Main effects and interaction effects
   - Provider-specific method rankings
   - Cross-provider consistency analysis

4. **Dimensional Analysis**
   - MANOVA across evaluation dimensions
   - Dimension-specific method comparisons
   - Correlation between dimensions
   - Factor analysis of evaluation scores

### **Secondary Analyses**

1. **Template Type Effects**
   - Performance by clinical domain
   - Template complexity interactions
   - Domain-specific method preferences

2. **Efficiency Analysis**
   - Execution time comparisons
   - Token usage analysis
   - Cost-effectiveness evaluation

3. **Error Pattern Analysis**
   - Qualitative error categorization
   - Failure mode identification
   - Method-specific error patterns

### **Statistical Power**

- **Effect Size Detection**: Medium effects (d=0.5) with 80% power
- **Alpha Level**: 0.05 with multiple comparison corrections
- **Sample Size**: 15+ observations per complexity level
- **Bootstrap Resampling**: 1000 iterations for robust CI

## 🎯 Experimental Workflow

### **Phase 1: Setup**
1. Template preparation and validation
2. Query set development and complexity assignment
3. Vector database initialization
4. LLM client configuration

### **Phase 2: Data Collection**
1. Systematic experiment execution
2. Real-time monitoring and quality control
3. Intermediate result validation
4. Error handling and retry logic

### **Phase 3: Analysis**
1. Data cleaning and validation
2. Statistical analysis execution
3. Effect size and significance testing
4. Visualization and reporting

### **Phase 4: Validation**
1. Human expert evaluation subset
2. Inter-rater reliability assessment
3. Correlation with automated scores
4. Bias detection and correction

## 📊 Expected Outcomes

### **Primary Hypotheses**

1. **H1**: RAG methods will significantly outperform LLM_DIRECT baseline
2. **H2**: Advanced RAG methods (HYBRID_RERANK) will show superior performance
3. **H3**: Performance will decrease with increasing query complexity
4. **H4**: Provider differences will be significant but smaller than method differences

### **Success Criteria**

- **Statistical Significance**: p < 0.05 for primary comparisons
- **Effect Size**: Cohen's d > 0.5 for meaningful differences
- **Practical Significance**: >10 point improvement in overall scores
- **Consistency**: Results replicated across providers and complexity levels

## 🔄 Quality Assurance

### **Data Quality**
- Automated validation checks
- Outlier detection and investigation
- Missing data handling protocols
- Reproducibility verification

### **Experimental Integrity**
- Randomization of query-template assignments
- Blinded evaluation where possible
- Version control for all code and data
- Audit trail maintenance

### **Statistical Validity**
- Assumption checking (normality, homoscedasticity)
- Robust statistical methods when assumptions violated
- Sensitivity analyses for key findings
- Cross-validation of predictive models
