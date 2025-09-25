#!/usr/bin/env python3
"""
Run a sample experiment to demonstrate the framework
Uses sample data and mock LLM responses for testing
"""

import json
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

def load_sample_data():
    """Load sample templates and queries"""
    
    data_dir = Path(__file__).parent.parent / "data"
    
    # Load sample template
    with open(data_dir / "templates/sample_template.json", 'r') as f:
        template = json.load(f)
    
    # Load sample query
    with open(data_dir / "queries/sample_query.json", 'r') as f:
        query = json.load(f)
    
    return template, query

def mock_llm_response(query, method="RAG_HYBRID_RERANK"):
    """Generate a mock LLM response for demonstration"""
    
    # Simulate different performance based on method
    base_scores = {
        "LLM_DIRECT": 75.0,
        "LLM_RAG_VECTOR": 82.0,
        "RAG_QUERY_EXPANSION": 84.0,
        "RAG_ADAPTIVE_CONTEXT": 83.5,
        "RAG_HYBRID_RERANK": 87.0
    }
    
    base_score = base_scores.get(method, 80.0)
    
    # Add some realistic variation
    variation = np.random.normal(0, 3)
    overall_score = max(0, min(100, base_score + variation))
    
    # Generate sub-scores
    content_accuracy = max(0, min(100, overall_score + np.random.normal(0, 2)))
    structure_quality = max(0, min(100, overall_score + np.random.normal(0, 1.5)))
    completeness = max(0, min(100, overall_score + np.random.normal(0, 2.5)))
    regulatory_compliance = max(0, min(100, overall_score + np.random.normal(0, 2)))
    
    return {
        "overall_score": round(overall_score, 1),
        "evaluation_scores": {
            "content_accuracy": round(content_accuracy, 1),
            "structure_quality": round(structure_quality, 1),
            "completeness": round(completeness, 1),
            "regulatory_compliance": round(regulatory_compliance, 1)
        },
        "execution_time": round(np.random.uniform(1.5, 4.0), 2),
        "token_usage": {
            "input": np.random.randint(1000, 2000),
            "output": np.random.randint(500, 1500)
        },
        "generated_content": f"[Mock TLF content generated using {method}]"
    }

def run_sample_experiment():
    """Run a complete sample experiment"""
    
    print("🧪 RUNNING SAMPLE EXPERIMENT")
    print("=" * 50)
    
    # Load sample data
    template, query = load_sample_data()
    print(f"✅ Loaded sample template: {template['template_id']}")
    print(f"✅ Loaded sample query: {query['query_id']}")
    
    # Define methods to test
    methods = [
        "LLM_DIRECT",
        "LLM_RAG_VECTOR", 
        "RAG_QUERY_EXPANSION",
        "RAG_ADAPTIVE_CONTEXT",
        "RAG_HYBRID_RERANK"
    ]
    
    # Run experiments for each method
    results = []
    
    print(f"\n🔄 Running experiments for {len(methods)} methods...")
    
    for i, method in enumerate(methods, 1):
        print(f"  {i}/{len(methods)} Testing {method}...")
        
        # Generate mock response
        response = mock_llm_response(query, method)
        
        # Create experiment result
        result = {
            "experiment_id": f"SAMPLE_{i:03d}",
            "timestamp": datetime.now().isoformat(),
            "method": method,
            "provider": "mock_llm",
            "query_id": query["query_id"],
            "template_id": template["template_id"],
            "complexity_level": query["complexity_level"],
            "therapeutic_area": query["therapeutic_area"],
            **response
        }
        
        results.append(result)
        print(f"    Score: {response['overall_score']:.1f}")
    
    # Save results
    output_dir = Path(__file__).parent.parent / "data/sample_results"
    output_dir.mkdir(exist_ok=True)
    
    results_file = output_dir / f"sample_experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Results saved to: {results_file}")
    
    # Create summary
    df = pd.DataFrame(results)
    summary = df.groupby('method')['overall_score'].agg(['mean', 'std', 'count']).round(2)
    
    print(f"\n📊 EXPERIMENT SUMMARY:")
    print("=" * 30)
    print(summary)
    
    # Find best method
    best_method = df.loc[df['overall_score'].idxmax(), 'method']
    best_score = df['overall_score'].max()
    
    print(f"\n🏆 Best performing method: {best_method} ({best_score:.1f})")
    
    return results_file, summary

def generate_sample_analysis(results_file):
    """Generate basic analysis from sample results"""
    
    print(f"\n📈 GENERATING SAMPLE ANALYSIS...")
    
    # Load results
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    df = pd.DataFrame(results)
    
    # Basic statistics
    print(f"\nBasic Statistics:")
    print(f"• Total experiments: {len(df)}")
    print(f"• Methods tested: {df['method'].nunique()}")
    print(f"• Mean overall score: {df['overall_score'].mean():.1f}")
    print(f"• Score range: {df['overall_score'].min():.1f} - {df['overall_score'].max():.1f}")
    
    # Method comparison
    method_stats = df.groupby('method').agg({
        'overall_score': ['mean', 'std'],
        'execution_time': 'mean'
    }).round(2)
    
    print(f"\nMethod Performance:")
    for method in df['method'].unique():
        method_data = df[df['method'] == method]
        mean_score = method_data['overall_score'].mean()
        mean_time = method_data['execution_time'].mean()
        print(f"• {method}: {mean_score:.1f} ± {method_data['overall_score'].std():.1f} ({mean_time:.1f}s)")
    
    return df

def main():
    """Main function"""
    
    print("🚀 CLINICAL TLF RAG EXPERIMENTS - SAMPLE RUN")
    print("=" * 60)
    print("This script demonstrates the experimental framework")
    print("using sample data and mock LLM responses.\n")
    
    try:
        # Run sample experiment
        results_file, summary = run_sample_experiment()
        
        # Generate analysis
        df = generate_sample_analysis(results_file)
        
        print(f"\n✅ SAMPLE EXPERIMENT COMPLETED SUCCESSFULLY!")
        print(f"\nNext steps:")
        print(f"1. Configure real LLM API keys in config/config.json")
        print(f"2. Add your clinical templates to data/templates/")
        print(f"3. Create your query sets in data/queries/")
        print(f"4. Run full experiments with real data")
        print(f"5. Generate publication figures and tables")
        
    except Exception as e:
        print(f"❌ Error running sample experiment: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
