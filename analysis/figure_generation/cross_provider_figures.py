#!/usr/bin/env python3
"""
Generate Cross-Provider Publication Tables & Figures (Real Results)
- Uses DeepSeek full results + OpenAI and Anthropic focused results
- Incorporates corrected Anthropic overall scores (manual extraction) alongside original
- Produces publication-ready CSV/TXT tables and PNG/PDF figures

Outputs are saved to: results/cross_provider_publication/
"""

import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

plt.style.use('default')
sns.set_style("whitegrid")

DPI = 300


PDF_DPI = 600

def save_figure(stem: str):
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    plt.savefig(png_path, dpi=DPI, bbox_inches='tight')
    plt.savefig(pdf_path, dpi=PDF_DPI, bbox_inches='tight')

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "cross_provider_publication"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------
# Loading real experiment data
# ----------------------------

def load_provider_results():
    """Load DeepSeek, OpenAI, Anthropic real experiment results."""
    results = {}
    # DeepSeek
    deepseek_file = ROOT / "results" / "deepseek" / "experiment_results_20250922_063953.json"
    if deepseek_file.exists():
        with open(deepseek_file, 'r', encoding='utf-8') as f:
            results['deepseek'] = json.load(f)
    # OpenAI
    openai_file = ROOT / "results" / "openai" / "focused_experiments_20250922_213026.json"
    if openai_file.exists():
        with open(openai_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            results['openai'] = data.get('results', [])
    # Anthropic
    anthropic_file = ROOT / "results" / "anthropic" / "focused_experiments_20250922_214045.json"
    if anthropic_file.exists():
        with open(anthropic_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            results['anthropic'] = data.get('results', [])
    return results


def to_dataframe(results_by_provider: dict) -> pd.DataFrame:
    """Convert results dict to a unified DataFrame."""
    rows = []
    for provider, exps in results_by_provider.items():
        for exp in exps:
            eval_scores = exp.get('evaluation_scores', {}) or {}
            token_usage = exp.get('token_usage', {}) or {}
            rows.append({
                'provider': provider,
                'experiment_id': exp.get('experiment_id'),
                'method': exp.get('method'),
                'complexity_level': exp.get('complexity_level'),
                'category': (exp.get('query_metadata') or {}).get('category'),
                'overall_score': exp.get('overall_score', eval_scores.get('overall_score', 0.0)),
                'content_accuracy': eval_scores.get('content_accuracy', 0.0),
                'structure_quality': eval_scores.get('structure_quality', 0.0),
                'completeness': eval_scores.get('completeness', 0.0),
                'regulatory_compliance': eval_scores.get('regulatory_compliance', 0.0),
                'success': exp.get('success', True),
                'prompt_tokens': token_usage.get('prompt_tokens', 0),
                'completion_tokens': token_usage.get('completion_tokens', 0),
                'total_tokens': token_usage.get('total_tokens', token_usage.get('prompt_tokens', 0) + token_usage.get('completion_tokens', 0)),
            })
    return pd.DataFrame(rows)


def load_anthropic_corrections():
    """Load corrected/manual Anthropic evaluation (overall scores) if available."""
    corrected_path = ROOT / "results" / "real_cross_provider_analysis" / "anthropic_manual_evaluation.json"
    summary_path = ROOT / "results" / "real_cross_provider_analysis" / "anthropic_corrected_summary.json"
    corrected = None
    summary = None
    if corrected_path.exists():
        with open(corrected_path, 'r', encoding='utf-8') as f:
            corrected = json.load(f)
    if summary_path.exists():
        with open(summary_path, 'r', encoding='utf-8') as f:
            summary = json.load(f)
    return corrected, summary



def integrate_anthropic_corrections(df: pd.DataFrame, corrected_detail) -> pd.DataFrame:
    """Integrate manual Anthropic corrections into the main DataFrame.
    Replaces overall_score and dimension scores for Anthropic rows where a manual
    evaluation entry exists matching experiment_id.
    """
    if not corrected_detail:
        return df
    df = df.copy()
    # Map experiment_id -> manual entry
    m = {e.get('experiment_id'): e for e in corrected_detail if isinstance(e, dict) and e.get('experiment_id')}
    if not m:
        return df
    mask = df['provider'] == 'anthropic'
    # Apply replacements
    for idx in df[mask].index:
        exp_id = df.at[idx, 'experiment_id']
        if exp_id in m:
            entry = m[exp_id]
            manual_overall = entry.get('manual_overall')
            manual_scores = entry.get('manual_scores') or {}
            if manual_overall is not None:
                df.at[idx, 'overall_score'] = float(manual_overall)
            # Replace dimensions if provided
            for k_src, k_dst in [
                ('content_accuracy', 'content_accuracy'),
                ('structure_quality', 'structure_quality'),
                ('completeness', 'completeness'),
                ('regulatory_compliance', 'regulatory_compliance'),
            ]:
                if k_src in manual_scores and manual_scores[k_src] is not None:
                    df.at[idx, k_dst] = float(manual_scores[k_src])
    return df


# ----------------------------
# Table generators (CSV + TXT)
# ----------------------------

def save_table(df: pd.DataFrame, basename: str, title: str):
    df.to_csv(OUT_DIR / f"{basename}.csv", index=False)
    # Also create a simple text table (journal appendix style)
    with open(OUT_DIR / f"{basename}.txt", 'w', encoding='utf-8') as f:
        f.write(title + "\n")
        f.write("=" * len(title) + "\n")
        f.write(','.join(map(str, df.columns)) + "\n")
        for _, row in df.iterrows():
            f.write(','.join(map(lambda x: f"{x}", row.values)) + "\n")


def table_provider_summary(df: pd.DataFrame, anthropic_corrected=None):
    valid_df = df[df['overall_score'] > 0]
    rows = []
    for provider in sorted(df['provider'].unique()):
        sub = df[df['provider'] == provider]
        sub_valid = valid_df[valid_df['provider'] == provider]
        rows.append({
            'Provider': provider,
            'Total_Experiments': len(sub),
            'Valid_Count': len(sub_valid),
            'Success_Rate_%': round(len(sub_valid) / max(1, len(sub)) * 100, 1),
            'Mean_Overall': round(sub_valid['overall_score'].mean(), 2) if len(sub_valid) else 0.0,
            'SD_Overall': round(sub_valid['overall_score'].std(), 2) if len(sub_valid) else 0.0,
            'Min_Overall': round(sub_valid['overall_score'].min(), 2) if len(sub_valid) else 0.0,
            'Max_Overall': round(sub_valid['overall_score'].max(), 2) if len(sub_valid) else 0.0,
        })
    table = pd.DataFrame(rows)
    save_table(table, 'Table_CP1_Provider_Summary', 'Table CP1. Provider Summary (Integrated: corrected Anthropic)')

    # Add corrected Anthropic (if present) as a separate small table
    if anthropic_corrected:
        corr = anthropic_corrected
        corr_table = pd.DataFrame({
            'Metric': ['Total_Experiments', 'Corrected_Valid', 'Corrected_Mean', 'Corrected_Min', 'Corrected_Max'],
            'Value': [
                corr.get('total_experiments'),
                corr.get('manual_valid'),
                round(np.mean(corr.get('corrected_scores', [])), 2) if corr.get('corrected_scores') else None,
                round(np.min(corr.get('corrected_scores', [])), 2) if corr.get('corrected_scores') else None,
                round(np.max(corr.get('corrected_scores', [])), 2) if corr.get('corrected_scores') else None,
            ]
        })
        save_table(corr_table, 'Table_CP1A_Anthropic_Corrected_Summary', 'Table CP1A. Anthropic Corrected Summary (Manual Extraction)')


def table_method_by_provider(df: pd.DataFrame, label_suffix=""):
    valid_df = df[df['overall_score'] > 0]
    grp = valid_df.groupby(['provider', 'method'])['overall_score'].agg(['count', 'mean', 'std']).reset_index()
    # 95% CI using normal approximation
    grp['se'] = grp['std'] / np.sqrt(grp['count'].clip(lower=1))
    grp['ci95_low'] = grp['mean'] - 1.96 * grp['se']
    grp['ci95_high'] = grp['mean'] + 1.96 * grp['se']
    grp = grp.round({'count': 0, 'mean': 2, 'std': 2, 'ci95_low': 2, 'ci95_high': 2})
    save_table(grp, f'Table_CP2_Method_by_Provider{label_suffix}', f'Table CP2{label_suffix}. Method Performance by Provider (Overall Scores, 95% CI)')


def table_complexity_by_provider(df: pd.DataFrame):
    valid_df = df[df['overall_score'] > 0]
    grp = valid_df.groupby(['provider', 'complexity_level'])['overall_score'].agg(['count', 'mean', 'std']).round(2).reset_index()
    save_table(grp, 'Table_CP3_Complexity_by_Provider', 'Table CP3. Complexity Level Performance by Provider')


def table_dimension_means_by_provider(df: pd.DataFrame):
    valid_df = df[df['overall_score'] > 0]
    dims = ['content_accuracy', 'structure_quality', 'completeness', 'regulatory_compliance']
    grp = valid_df.groupby('provider')[dims].mean().round(2).reset_index()
    save_table(grp, 'Table_CP4_Eval_Dimension_Means_by_Provider', 'Table CP4. Evaluation Dimension Means by Provider (Valid Only)')


# ----------------------------
# Figures
# ----------------------------

def fig_provider_boxplot(df: pd.DataFrame):
    valid_df = df[df['overall_score'] > 0]
    plt.figure(figsize=(10,6))
    sns.boxplot(data=valid_df, x='provider', y='overall_score')
    plt.xlabel('LLM Provider')
    plt.ylabel('Overall Score')
    plt.title('Provider Performance (Valid Scores)')
    plt.tight_layout()
    save_figure('Figure_CP1_Provider_Boxplot')
    plt.close()


def fig_rag_vs_direct(df: pd.DataFrame, anthropic_corrected=None):
    valid_df = df[df['overall_score'] > 0]
    subset = valid_df[valid_df['method'].isin(['LLM_DIRECT', 'RAG_HYBRID_RERANK'])]
    agg = subset.groupby(['provider', 'method'])['overall_score'].mean().unstack()
    plt.figure(figsize=(10,6))
    agg[['LLM_DIRECT', 'RAG_HYBRID_RERANK']].plot(kind='bar', ax=plt.gca())
    plt.ylabel('Mean Overall Score')
    plt.title('RAG_HYBRID_RERANK vs LLM_DIRECT by Provider (Original)')
    plt.legend(title='Method')
    plt.tight_layout()
    save_figure('Figure_CP2_RAG_vs_Direct_Original')
    plt.close()

    # Overlay corrected Anthropic (if available)
    if anthropic_corrected and 'method_performance' in anthropic_corrected:
        perf = anthropic_corrected['method_performance']
        if 'LLM_DIRECT' in perf and 'RAG_HYBRID_RERANK' in perf:
            corr_vals = {
                'LLM_DIRECT': perf['LLM_DIRECT']['mean'],
                'RAG_HYBRID_RERANK': perf['RAG_HYBRID_RERANK']['mean']
            }
            # Create a tiny overlay bar chart for Anthropic only
            plt.figure(figsize=(6,4))
            methods = ['LLM_DIRECT', 'RAG_HYBRID_RERANK']
            plt.bar(methods, [agg.loc['anthropic'][m] if 'anthropic' in agg.index and m in agg.columns else 0 for m in methods],
                    color=['#9999ff', '#ff9999'], alpha=0.6, label='Original')
            plt.bar([m+" (corr)" for m in methods], [corr_vals[m] for m in methods],
                    color=['#6666ff', '#ff6666'], alpha=0.8, label='Corrected')
            plt.ylabel('Mean Overall Score')
            plt.title('Anthropic: Original vs Corrected (Manual Extraction)')
            plt.legend()
            plt.tight_layout()
            save_figure('Figure_CP2A_Anthropic_Original_vs_Corrected')
            plt.close()


def fig_provider_method_heatmap(df: pd.DataFrame):
    valid_df = df[df['overall_score'] > 0]
    pivot = valid_df.pivot_table(values='overall_score', index='provider', columns='method', aggfunc='mean')
    plt.figure(figsize=(12,6))
    sns.heatmap(pivot, annot=True, fmt='.1f', cmap='viridis')
    plt.title('Provider × Method Mean Overall Score (Valid Only)')
    plt.xlabel('Method')
    plt.ylabel('Provider')
    plt.tight_layout()
    save_figure('Figure_CP3_Provider_Method_Heatmap')
    plt.close()


def fig_eval_dimension_heatmap(df: pd.DataFrame):
    valid_df = df[df['overall_score'] > 0]
    dims = ['content_accuracy', 'structure_quality', 'completeness', 'regulatory_compliance']
    pivot = valid_df.groupby('provider')[dims].mean()
    plt.figure(figsize=(8,6))
    sns.heatmap(pivot.T, annot=True, fmt='.1f', cmap='YlOrRd')
    plt.title('Evaluation Dimensions by Provider (Valid Only)')
    plt.xlabel('Provider')
    plt.ylabel('Dimension')
    plt.tight_layout()
    save_figure('Figure_CP4_Eval_Dimensions_by_Provider')
    plt.close()


def fig_score_distributions(df: pd.DataFrame):
    valid_df = df[df['overall_score'] > 0]
    plt.figure(figsize=(10,6))
    providers = list(valid_df['provider'].unique())
    colors = sns.color_palette(n_colors=len(providers))
    bins = np.linspace(valid_df['overall_score'].min(), valid_df['overall_score'].max(), 20)
    for i, provider in enumerate(providers):
        vals = valid_df[valid_df['provider'] == provider]['overall_score'].dropna().values
        plt.hist(vals, bins=bins, density=True, alpha=0.35, color=colors[i], label=provider, edgecolor='none')
    plt.xlabel('Overall Score')
    plt.ylabel('Density')
    plt.title('Score Distributions by Provider (Valid Only)')
    plt.legend()
    plt.tight_layout()
    save_figure('Figure_CP5_Score_Distributions')
    plt.close()


# ----------------------------
# Statistical analyses (ANOVA, pairwise tests)
# ----------------------------

def _eta_squared_from_groups(groups, all_values):
    try:
        gm = np.mean(all_values)
        ss_total = np.sum((all_values - gm) ** 2)
        ss_between = 0.0
        for g in groups:
            if len(g) == 0:
                continue
            ss_between += len(g) * (np.mean(g) - gm) ** 2
        return (ss_between / ss_total) if ss_total > 0 else np.nan
    except Exception:
        return np.nan


def table_anova_and_pairwise(df: pd.DataFrame):
    valid_df = df[df['overall_score'] > 0].copy()

    # --- Provider-level one-way ANOVA (overall_score ~ provider)
    providers = sorted(valid_df['provider'].unique())
    groups = [valid_df.loc[valid_df['provider'] == p, 'overall_score'].dropna().values for p in providers]
    groups = [g for g in groups if len(g) > 1]
    rows_anova = []
    if len(groups) >= 2:
        f_stat, p_val = stats.f_oneway(*groups)
        eta_sq = _eta_squared_from_groups(groups, valid_df['overall_score'].values)
        rows_anova.append({
            'Scope': 'Across Providers',
            'Provider': 'ALL',
            'Factor': 'provider',
            'k_groups': len(providers),
            'N': int(valid_df.shape[0]),
            'F': round(float(f_stat), 4),
            'p_value': round(float(p_val), 6),
            'eta_squared': round(float(eta_sq), 4) if eta_sq == eta_sq else np.nan,
        })

    # --- Within-provider one-way ANOVA across methods
    for p in providers:
        sub = valid_df[valid_df['provider'] == p]
        methods = sorted(sub['method'].dropna().unique())
        method_groups = [sub.loc[sub['method'] == m, 'overall_score'].dropna().values for m in methods]
        usable = [g for g in method_groups if len(g) > 1]
        if len(usable) >= 2:
            f_stat, p_val = stats.f_oneway(*usable)
            eta_sq = _eta_squared_from_groups(usable, sub['overall_score'].values)
            rows_anova.append({
                'Scope': 'Within Provider',
                'Provider': p,
                'Factor': 'method',
                'k_groups': len(methods),
                'N': int(sub.shape[0]),
                'F': round(float(f_stat), 4),
                'p_value': round(float(p_val), 6),
                'eta_squared': round(float(eta_sq), 4) if eta_sq == eta_sq else np.nan,
            })

    anova_df = pd.DataFrame(rows_anova)
    save_table(anova_df, 'Table_CP5_ANOVA_Summary', 'Table CP5. ANOVA Summary (Overall Scores)')

    # --- Pairwise method tests within each provider (Welch t-test, Bonferroni correction)
    pair_rows = []
    for p in providers:
        sub = valid_df[valid_df['provider'] == p]
        methods = sorted(sub['method'].dropna().unique())
        if len(methods) < 2:
            continue
        # number of comparisons for Bonferroni
        m_comp = int(len(methods) * (len(methods) - 1) / 2)
        for i in range(len(methods)):
            for j in range(i + 1, len(methods)):
                a, b = methods[i], methods[j]
                va = sub.loc[sub['method'] == a, 'overall_score'].dropna().values
                vb = sub.loc[sub['method'] == b, 'overall_score'].dropna().values
                if len(va) == 0 or len(vb) == 0:
                    continue
                t_stat, p_val = stats.ttest_ind(va, vb, equal_var=False)
                p_adj = min(float(p_val) * m_comp, 1.0)
                # Cohen's d (pooled)
                d = np.nan
                if len(va) > 1 and len(vb) > 1:
                    s1, s2 = np.std(va, ddof=1), np.std(vb, ddof=1)
                    n1, n2 = len(va), len(vb)
                    sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / max(n1 + n2 - 2, 1))
                    if sp > 0:
                        d = (np.mean(va) - np.mean(vb)) / sp
                pair_rows.append({
                    'Provider': p,
                    'Method_A': a,
                    'Method_B': b,
                    'n_A': len(va),
                    'n_B': len(vb),
                    'mean_A': round(float(np.mean(va)), 2),
                    'mean_B': round(float(np.mean(vb)), 2),
                    'diff(A-B)': round(float(np.mean(va) - np.mean(vb)), 2),
                    't_stat': round(float(t_stat), 4),
                    'p_value': round(float(p_val), 6),
                    'p_value_bonferroni': round(float(p_adj), 6),
                    'cohen_d': round(float(d), 4) if d == d else np.nan,
                })

def table_rag_vs_direct_significance(df: pd.DataFrame):
    valid_df = df[df['overall_score'] > 0]
    providers = sorted(valid_df['provider'].unique())
    results = []
    # First pass to collect raw p-values for adjustment across providers
    tmp = []
    for p in providers:
        sub = valid_df[valid_df['provider'] == p]
        dir_vals = sub.loc[sub['method'] == 'LLM_DIRECT', 'overall_score'].dropna().values
        rag_vals = sub.loc[sub['method'] == 'RAG_HYBRID_RERANK', 'overall_score'].dropna().values
        if len(dir_vals) == 0 or len(rag_vals) == 0:
            continue
        t_stat, p_val = stats.ttest_ind(rag_vals, dir_vals, equal_var=False)
        mean_dir = float(np.mean(dir_vals))
        mean_rag = float(np.mean(rag_vals))
        # Cohen's d using pooled SD
        d = np.nan
        if len(dir_vals) > 1 and len(rag_vals) > 1:
            s1, s2 = np.std(rag_vals, ddof=1), np.std(dir_vals, ddof=1)
            n1, n2 = len(rag_vals), len(dir_vals)
            sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / max(n1 + n2 - 2, 1))
            if sp > 0:
                d = (mean_rag - mean_dir) / sp
        tmp.append({
            'Provider': p,
            'n_DIRECT': len(dir_vals),
            'n_RAG': len(rag_vals),
            'mean_DIRECT': round(mean_dir, 2),
            'mean_RAG': round(mean_rag, 2),
            'diff(RAG-DIRECT)': round(mean_rag - mean_dir, 2),
            't_stat': round(float(t_stat), 4),
            'p_value': float(p_val),
            'cohen_d': round(float(d), 4) if d == d else np.nan,
        })
    # Holm step-down adjustment across providers
    m = max(1, len(tmp))
    if m > 1:
        order = sorted(range(m), key=lambda i: tmp[i]['p_value'])
        holm_adj = [None] * m
        prev = 0.0
        for rank, idx in enumerate(order):
            adj = min(tmp[idx]['p_value'] * (m - rank), 1.0)
            adj = max(adj, prev)
            holm_adj[idx] = adj
            prev = adj
    else:
        holm_adj = [tmp[0]['p_value']] if tmp else []

    for i, r in enumerate(tmp):
        p_adj = holm_adj[i]
        if p_adj < 1e-4:
            star = '****'
        elif p_adj < 1e-3:
            star = '***'
        elif p_adj < 1e-2:
            star = '**'
        elif p_adj < 0.05:
            star = '*'
        else:
            star = 'ns'
        direction = 'RAG>DIRECT' if r['diff(RAG-DIRECT)'] > 0 else ('DIRECT>RAG' if r['diff(RAG-DIRECT)'] < 0 else 'tie')
        results.append({
            **{k: v for k, v in r.items() if k != 'p_value'},
            'p_value': round(r['p_value'], 6),
            'p_value_holm': round(p_adj, 6),
            'signif': star,
            'direction': direction,
        })

    out = pd.DataFrame(results)
    save_table(out, 'Table_CP7_RAG_vs_DIRECT_Significance_by_Provider', 'Table CP7. RAG_HYBRID_RERANK vs LLM_DIRECT by Provider (Welch; Holm-adjusted across providers)')



def fig_methods_ci_by_provider(df: pd.DataFrame):
    valid_df = df[df['overall_score'] > 0]
    methods_focus = ['LLM_DIRECT', 'RAG_HYBRID_RERANK']
    agg = (valid_df[valid_df['method'].isin(methods_focus)]
           .groupby(['provider', 'method'])['overall_score']
           .agg(['count', 'mean', 'std']).reset_index())
    if agg.empty:
        return
    agg['se'] = agg['std'] / np.sqrt(agg['count'].clip(lower=1))
    agg['ci95'] = 1.96 * agg['se']

    plt.figure(figsize=(10, 6))
    providers = sorted(agg['provider'].unique())
    x = np.arange(len(providers))
    width = 0.35

    for idx, m in enumerate(methods_focus):
        sub = agg[agg['method'] == m].set_index('provider')
        means = [sub.loc[p, 'mean'] if p in sub.index else np.nan for p in providers]
        cis = [sub.loc[p, 'ci95'] if p in sub.index else 0.0 for p in providers]
        plt.bar(x + (idx - 0.5) * width, means, width, label=m, yerr=cis, capsize=4, alpha=0.8)

    plt.xticks(x, providers)
    plt.ylabel('Mean Overall Score (±95% CI)')
    plt.title('LLM_DIRECT vs RAG_HYBRID_RERANK: Mean ± 95% CI by Provider')
    plt.legend(title='Method')
    # Annotate significance (Holm-adjusted across providers) and effect sizes
    ann = []
    for p in providers:
        sub_vals = valid_df[(valid_df['provider'] == p) & (valid_df['method'].isin(methods_focus))]

# ----------------------------
# Cost-efficiency (token-normalized) and Mixed-effects
# ----------------------------

def table_token_efficiency(df: pd.DataFrame):
    valid = df[(df['overall_score'] > 0) & (df['total_tokens'] > 0)].copy()
    if valid.empty:
        return
    valid['score_per_1k_tokens'] = valid['overall_score'] / (valid['total_tokens'] / 1000.0)
    grp = (valid.groupby(['provider', 'method'])
           .agg(count=('score_per_1k_tokens', 'count'),
                mean=('score_per_1k_tokens', 'mean'),
                std=('score_per_1k_tokens', 'std'))
           .reset_index())
    grp['mean'] = grp['mean'].round(3)
    grp['std'] = grp['std'].round(3)
    save_table(grp, 'Table_CP8_Token_Efficiency_by_Provider_Method',
               'Table CP8. Token-Normalized Efficiency (Score per 1K tokens) by Provider × Method')


def fig_token_efficiency_bars(df: pd.DataFrame):
    valid = df[(df['overall_score'] > 0) & (df['total_tokens'] > 0)].copy()
    if valid.empty:
        return
    valid['score_per_1k_tokens'] = valid['overall_score'] / (valid['total_tokens'] / 1000.0)
    methods_focus = ['LLM_DIRECT', 'RAG_HYBRID_RERANK']
    agg = (valid[valid['method'].isin(methods_focus)]
           .groupby(['provider', 'method'])['score_per_1k_tokens']
           .agg(['count', 'mean', 'std']).reset_index())
    if agg.empty:
        return
    agg['se'] = agg['std'] / np.sqrt(agg['count'].clip(lower=1))
    agg['ci95'] = 1.96 * agg['se']
    plt.figure(figsize=(10, 6))
    providers = sorted(agg['provider'].unique())
    x = np.arange(len(providers))
    width = 0.35
    for idx, m in enumerate(methods_focus):
        sub = agg[agg['method'] == m].set_index('provider')
        means = [sub.loc[p, 'mean'] if p in sub.index else np.nan for p in providers]
        cis = [sub.loc[p, 'ci95'] if p in sub.index else 0.0 for p in providers]
        plt.bar(x + (idx - 0.5) * width, means, width, label=m, yerr=cis, capsize=4, alpha=0.85)
    plt.xticks(x, providers)
    plt.ylabel('Score per 1K tokens (±95% CI)')
    plt.title('Token-Normalized Efficiency by Provider (LLM_DIRECT vs RAG_HYBRID_RERANK)')
    plt.legend(title='Method')
    plt.tight_layout()
    save_figure('Figure_CP8_Token_Efficiency_by_Provider')
    plt.close()


def fig_score_vs_tokens_scatter(df: pd.DataFrame):
    valid = df[(df['overall_score'] > 0) & (df['total_tokens'] > 0)].copy()
    if valid.empty:
        return
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=valid, x='total_tokens', y='overall_score', hue='provider', style='method', alpha=0.7)
    plt.xlabel('Total tokens')
    plt.ylabel('Overall Score')
    plt.title('Score vs. Token Usage (All Providers/Methods)')
    plt.tight_layout()
    save_figure('Figure_CP8B_Score_vs_Tokens_Scatter')
    plt.close()


def mixed_effects_model(df: pd.DataFrame):
    """Fit mixed-effects model with random intercept by category; write summary.
    If statsmodels is not available or fitting fails, write a clear note instead.
    """
    valid = df[df['overall_score'] > 0].copy()
    # Require provider, method, and category for grouping
    valid = valid.dropna(subset=['provider', 'method', 'category'])
    if valid.empty:
        with open(OUT_DIR / 'Table_CP9_Mixed_Effects_Summary.txt', 'w', encoding='utf-8') as f:
            f.write('Mixed-effects model not run: missing provider/method/category or no valid data.\n')
        return
    try:
        import statsmodels.api as sm  # type: ignore
        import statsmodels.formula.api as smf  # type: ignore
    except Exception as e:
        with open(OUT_DIR / 'Table_CP9_Mixed_Effects_Summary.txt', 'w', encoding='utf-8') as f:
            f.write('Mixed-effects model not run: statsmodels not available.\n')
            f.write(f'Import error: {e}\n')
        return
    # Encode complexity_level as categorical
    valid['complexity_level'] = valid['complexity_level'].astype('category')
    formula = 'overall_score ~ C(provider) * C(method) + C(complexity_level)'
    try:
        model = smf.mixedlm(formula, valid, groups=valid['category'])
        result = model.fit(method='lbfgs', reml=False)
        with open(OUT_DIR / 'Table_CP9_Mixed_Effects_Summary.txt', 'w', encoding='utf-8') as f:
            f.write('Mixed Effects Model (random intercept by category)\n')
            f.write('=' * 60 + '\n')
            f.write(str(result.summary()) + '\n')
    except Exception as e:
        with open(OUT_DIR / 'Table_CP9_Mixed_Effects_Summary.txt', 'w', encoding='utf-8') as f:
            f.write('Mixed-effects model failed to fit.\n')
            f.write(f'Error: {e}\n')


# ----------------------------
# Main
# ----------------------------

def main():
    print("Generating cross-provider publication assets from real results...")
    prov_results = load_provider_results()
    if not prov_results:
        raise FileNotFoundError("No provider results found.")

    df = to_dataframe(prov_results)
    print(f"Loaded {len(df)} experiments from providers: {sorted(df['provider'].unique())}")

    corrected_detail, corrected_summary = load_anthropic_corrections()
    # Integrate corrected Anthropic scores into main analyses
    df = integrate_anthropic_corrections(df, corrected_detail)

    # Tables
    table_provider_summary(df, anthropic_corrected=corrected_summary)
    table_method_by_provider(df)
    table_complexity_by_provider(df)
    table_dimension_means_by_provider(df)
    table_anova_and_pairwise(df)
    table_rag_vs_direct_significance(df)
    table_token_efficiency(df)
    mixed_effects_model(df)


    # Figures
    fig_provider_boxplot(df)
    fig_rag_vs_direct(df, anthropic_corrected=corrected_summary)
    fig_provider_method_heatmap(df)
    fig_eval_dimension_heatmap(df)
    fig_score_distributions(df)
    fig_methods_ci_by_provider(df)
    fig_token_efficiency_bars(df)
    fig_score_vs_tokens_scatter(df)

    # Manifest and summary
    manifest = {
        "generated_at": datetime.now().isoformat(),
        "inputs": {
            "deepseek": str((ROOT / "results" / "deepseek" / "experiment_results_20250922_063953.json").resolve()),
            "openai": str((ROOT / "results" / "openai" / "focused_experiments_20250922_213026.json").resolve()),
            "anthropic": str((ROOT / "results" / "anthropic" / "focused_experiments_20250922_214045.json").resolve()),
            "anthropic_manual_detail": str((ROOT / "results" / "real_cross_provider_analysis" / "anthropic_manual_evaluation.json").resolve()),
            "anthropic_corrected_summary": str((ROOT / "results" / "real_cross_provider_analysis" / "anthropic_corrected_summary.json").resolve())
        },
        "outputs": sorted([p.name for p in OUT_DIR.glob('*')])
    }
    with open(OUT_DIR / 'FILE_MANIFEST.json', 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Brief MD summary for the paper assets
    md = []
    md.append("# Cross-Provider Publication Assets (Real Results)\n")
    md.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    md.append("\n## Tables\n")
    md.extend([
        "- Table_CP1_Provider_Summary.csv/.txt",
        "- Table_CP1A_Anthropic_Corrected_Summary.csv/.txt (manual extraction)",
        "- Table_CP2_Method_by_Provider.csv/.txt",
        "- Table_CP3_Complexity_by_Provider.csv/.txt",
        "- Table_CP4_Eval_Dimension_Means_by_Provider.csv/.txt",
        "- Table_CP5_ANOVA_Summary.csv/.txt",
        "- Table_CP6_Pairwise_Method_Tests_by_Provider.csv/.txt",
        "- Table_CP7_RAG_vs_DIRECT_Significance_by_Provider.csv/.txt",
        "- Table_CP8_Token_Efficiency_by_Provider_Method.csv/.txt",
        "- Table_CP9_Mixed_Effects_Summary.txt",
    ])
    md.append("\n## Figures\n")
    md.append("All figures are available in PNG (300 dpi) and PDF (600 dpi).\n")
    md.extend([
        "- Figure_CP1_Provider_Boxplot.png",
        "- Figure_CP2_RAG_vs_Direct_Original.png",
        "- Figure_CP2A_Anthropic_Original_vs_Corrected.png",
        "- Figure_CP3_Provider_Method_Heatmap.png",
        "- Figure_CP4_Eval_Dimensions_by_Provider.png",
        "- Figure_CP5_Score_Distributions.png",
        "- Figure_CP6_Methods_CI_by_Provider.png",
        "- Figure_CP8_Token_Efficiency_by_Provider.png",
        "- Figure_CP8B_Score_vs_Tokens_Scatter.png",
    ])
    with open(OUT_DIR / 'README_PUBLICATION_ASSETS.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))

    print(f"Assets saved to: {OUT_DIR}")


if __name__ == '__main__':
    main()

