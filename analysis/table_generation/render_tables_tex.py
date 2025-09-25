import json
from pathlib import Path
from collections import defaultdict
import random

ROOT = Path('unified_experiments')
RES = ROOT / 'results'
ASSETS = RES / 'publication_assets'
ASSETS.mkdir(parents=True, exist_ok=True)

# Prefer clean_multi latest deepseek results; fallback to unified sessions
rows = []
cm_root = Path('clean_multi_llm_experiments') / 'results' / 'deepseek'
cm_jsons = sorted(cm_root.glob('experiment_results_*.json'))
if cm_jsons:
    latest = cm_jsons[-1]
    n_total = n_skip_success_false = n_skip_no_score = n_appended = 0
    with open(latest, encoding='utf-8') as f:
        data = json.load(f)
        for r in data:
            n_total += 1
            if r.get('success') is False:
                n_skip_success_false += 1
                continue
            sc = r.get('evaluation_scores', {}) or {}
            oq = sc.get('overall_quality', r.get('overall_quality', sc.get('overall_score', r.get('overall_score'))))
            try:
                oq = float(oq)
                if oq > 1.5:
                    oq = oq / 100.0
            except Exception:
                n_skip_no_score += 1
                continue
            rows.append({
                'method': (r.get('method') or '').lower(),
                'complexity': r.get('complexity_level'),
                'category': (r.get('query_metadata') or {}).get('category') or 'unknown',
                'overall_quality': oq,
                'agreement': sc.get('expert_agreement_level')
            })
            n_appended += 1
else:
    # Discover sessions dynamically: prefer final_results.json, else the latest intermediate
    sess_dirs = sorted([p for p in RES.glob('experiment_session_*') if p.is_dir()])
    json_paths = []
    for s in sess_dirs:
        pf = s / 'final_results.json'
        if pf.exists():
            json_paths.append(pf)
        else:
            candidates = sorted(s.glob('intermediate_results_*.json'))
            if candidates:
                json_paths.append(candidates[-1])
    for p in json_paths:
        with open(p, encoding='utf-8') as f:
            for r in json.load(f):
                if not r.get('success'):
                    continue
                cfg = r.get('config', {})
                sc = r.get('evaluation_scores', {})
                oq = sc.get('overall_quality')
                if isinstance(oq, (int, float)):
                    rows.append({
                        'method': (cfg.get('method') or '').lower(),
                        'complexity': int(cfg.get('query_complexity')) if cfg.get('query_complexity') is not None else None,
                        'category': cfg.get('template_category') or 'unknown',
                        'overall_quality': float(oq),
                        'agreement': sc.get('expert_agreement_level')
                    })

# Utils

def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None

def bootstrap_ci(xs, B=2000, alpha=0.05, seed=42):
    xs = [x for x in xs if x is not None]
    if not xs:
        return (None, None)
    rng = random.Random(seed)
    n = len(xs)
    bs = []
    for _ in range(B):
        sample = [xs[rng.randrange(n)] for __ in range(n)]
        bs.append(sum(sample) / n)
    bs.sort()
    lo = bs[int((alpha/2)*B)]
    hi = bs[int((1-alpha/2)*B)-1]
    return lo, hi

def bootstrap_delta_ci(xs, ys, B=2000, alpha=0.05, seed=42):
    xs = [x for x in xs if x is not None]
    ys = [y for y in ys if y is not None]
    if not xs or not ys:
        return (None, None)

    rng = random.Random(seed)
    nx, ny = len(xs), len(ys)
    bs = []
    for _ in range(B):
        sx = [xs[rng.randrange(nx)] for __ in range(nx)]
        sy = [ys[rng.randrange(ny)] for __ in range(ny)]
        bs.append((sum(sx)/nx) - (sum(sy)/ny))
    bs.sort()
    lo = bs[int((alpha/2)*B)]
    hi = bs[int((1-alpha/2)*B)-1]
    return lo, hi

# Groupings
by_method = defaultdict(list)
by_category = defaultdict(list)
by_complexity = defaultdict(list)
for r in rows:
    by_method[r['method']].append(r['overall_quality'])
    by_category[r['category']].append(r['overall_quality'])
    by_complexity[r['complexity']].append(r['overall_quality'])

# Prepare method table rows
method_stats = []
for m, vals in by_method.items():
    mmean = mean(vals)
    lo, hi = bootstrap_ci(vals)
    n = len(vals)
    method_stats.append((m, n, mmean, lo, hi))
method_stats.sort(key=lambda t: (t[2] if t[2] is not None else -1), reverse=True)
# Debug snapshot
try:
    dbg = []
    dbg.append(f"cm_jsons={len(cm_jsons) if 'cm_jsons' in globals() else 0} latest={(str(latest) if 'latest' in globals() else 'N/A')}")
    dbg.append(f"rows={len(rows)}")
    dbg.append("methods=" + ", ".join(f"{k}:{len(v)}" for k,v in sorted(by_method.items())))
    (ASSETS / 'debug_tables_render.txt').write_text("\n".join(dbg), encoding='utf-8')
except Exception:
    pass


# Baseline direct
direct_vals = by_method.get('llm_direct', [])
direct_mean = mean(direct_vals)

method_table_lines = []
for m, n, mmean, lo, hi in method_stats:
    delta = (mmean - direct_mean) if (mmean is not None and direct_mean is not None) else None
    method_table_lines.append((m, n, mmean, lo, hi, delta))

# Complexity table
cx_stats = []
for c in sorted(by_complexity):
    vals = by_complexity[c]
    mmean = mean(vals)
    lo, hi = bootstrap_ci(vals)
    cx_stats.append((c, len(vals), mmean, lo, hi))

# Category table
cat_stats = []
for cat in sorted(by_category):
    vals = by_category[cat]
    mmean = mean(vals)
    lo, hi = bootstrap_ci(vals)
    cat_stats.append((cat, len(vals), mmean, lo, hi))
cat_stats.sort(key=lambda t: t[2] if t[2] is not None else -1, reverse=True)

# Family deltas
families = {
    'Direct': ['llm_direct', 'LLM_DIRECT'],
    'Vector RAG': ['llm_rag_vector', 'LLM_RAG_VECTOR'],
    'Query Expansion': ['rag_query_expansion', 'RAG_QUERY_EXPANSION'],
    'Adaptive Context': ['rag_adaptive_context', 'RAG_ADAPTIVE_CONTEXT'],
    'Hybrid Rerank': ['rag_hybrid_rerank', 'RAG_HYBRID_RERANK'],
}
family_vals = {name: [r['overall_quality'] for r in rows if r['method'] in mem] for name, mem in families.items()}
family_mean = {k: mean(v) for k,v in family_vals.items()}
family_delta = {k: (family_mean[k] - family_mean['Direct']) if (family_mean[k] is not None and family_mean['Direct'] is not None) else None for k in family_mean}
family_delta_ci = {k: (None, None) if k=='Direct' else bootstrap_delta_ci(family_vals[k], family_vals['Direct']) for k in family_vals}

agree_mean = mean([r.get('agreement') for r in rows if isinstance(r.get('agreement'), (int,float))])

# Formatting helpers

def fmt(x, digits=3):
    return (f"{x:.{digits}f}" if isinstance(x, (int,float)) and x is not None else "")

row_end = r" \\"  # LaTeX row end

# Methods table
tex_method = []
tex_method.append("% Auto-generated: method performance with 95% CIs and Δ vs direct")
tex_method.append("\\begin{table*}[t]")
tex_method.append("  \\centering")
tex_method.append("  \\caption{Overall quality by method (mean [95\\% CI]) and effect size vs direct (Δ).}")
tex_method.append("  \\label{tab:method}")
tex_method.append("  \\begin{tabular}{l r c c}")
tex_method.append("    \\toprule")
tex_method.append("    Method & $n$ & Mean [95\\% CI] & $\\Delta$ vs direct" + row_end)
tex_method.append("    \\midrule")
for m, n, mmean, lo, hi, delta in method_table_lines:
    sign = '+' if (delta is not None and delta >= 0) else ''
    tex_method.append(f"    {m} & {n} & {fmt(mmean)} [{fmt(lo)}, {fmt(hi)}] & {sign}{fmt(delta)}" + row_end)
tex_method.append("    \\bottomrule")
tex_method.append("  \\end{tabular}")
tex_method.append("\\end{table*}")
(ASSETS / 'table_method_performance.tex').write_text("\n".join(tex_method), encoding='utf-8')

# Complexity table
tex_cx = []
tex_cx.append("% Auto-generated: complexity-level performance with 95% CIs")
tex_cx.append("\\begin{table}[t]")
tex_cx.append("  \\centering")
tex_cx.append("  \\caption{Overall quality by query complexity level (mean [95\\% CI]).}")
tex_cx.append("  \\label{tab:complexity}")
tex_cx.append("  \\begin{tabular}{c r c}")
tex_cx.append("    \\toprule")
tex_cx.append("    Level & $n$ & Mean [95\\% CI]" + row_end)
tex_cx.append("    \\midrule")
for c, n, mmean, lo, hi in cx_stats:
    tex_cx.append(f"    L{c} & {n} & {fmt(mmean)} [{fmt(lo)}, {fmt(hi)}]" + row_end)
tex_cx.append("    \\bottomrule")
tex_cx.append("  \\end{tabular}")
tex_cx.append("\\end{table}")
(ASSETS / 'table_complexity_summary.tex').write_text("\n".join(tex_cx), encoding='utf-8')

# Category table
tex_cat = []
tex_cat.append("% Auto-generated: category performance with 95% CIs")
tex_cat.append("\\begin{table}[t]")
tex_cat.append("  \\centering")
tex_cat.append("  \\caption{Overall quality by category (mean [95\\% CI]).}")
tex_cat.append("  \\label{tab:category}")
tex_cat.append("  \\begin{tabular}{l r c}")
tex_cat.append("    \\toprule")
tex_cat.append("    Category & $n$ & Mean [95\\% CI]" + row_end)
tex_cat.append("    \\midrule")
for cat, n, mmean, lo, hi in cat_stats:
    tex_cat.append(f"    {cat} & {n} & {fmt(mmean)} [{fmt(lo)}, {fmt(hi)}]" + row_end)
tex_cat.append("    \\bottomrule")
tex_cat.append("  \\end{tabular}")
tex_cat.append("\\end{table}")
(ASSETS / 'table_category_summary.tex').write_text("\n".join(tex_cat), encoding='utf-8')

# Family delta table
tex_fam = []
tex_fam.append("% Auto-generated: family-level Δ vs direct with bootstrap CIs")
tex_fam.append("\\begin{table}[t]")
tex_fam.append("  \\centering")
tex_fam.append("  \\caption{Effect size (Δ) vs direct by method family with bootstrap 95\\% CIs.}")
tex_fam.append("  \\label{tab:family}")
tex_fam.append("  \\begin{tabular}{l r c c}")
tex_fam.append("    \\toprule")
tex_fam.append("    Family & $n$ & Mean & $\\Delta$ [95\\% CI]" + row_end)
tex_fam.append("    \\midrule")
for name in ['Direct','Vector RAG','Query Expansion','Adaptive Context','Hybrid Rerank']:
    vals = family_vals[name]
    n = len(vals)
    mmean = family_mean[name]
    d = family_delta[name]
    lo, hi = family_delta_ci[name]
    if name == 'Direct':
        tex_fam.append(f"    {name} & {n} & {fmt(mmean)} & 0.000 [-, -]" + row_end)
    else:
        sign = '+' if (d is not None and d >= 0) else ''
        tex_fam.append(f"    {name} & {n} & {fmt(mmean)} & {sign}{fmt(d)} [{fmt(lo)}, {fmt(hi)}]" + row_end)
tex_fam.append("    \\bottomrule")
tex_fam.append("  \\end{tabular}")
tex_fam.append("\\end{table}")
(ASSETS / 'table_family_delta.tex').write_text("\n".join(tex_fam), encoding='utf-8')

print('Wrote LaTeX tables to', ASSETS)

