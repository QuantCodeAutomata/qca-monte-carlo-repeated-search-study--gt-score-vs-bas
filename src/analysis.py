"""
Statistical Analysis and Visualization for GT-Score Experiments

Generates Tables 1-5 and Figures 1-3 from experiment results.
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Tuple

sns.set_style("whitegrid")
OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "figures").mkdir(exist_ok=True)
(OUTPUT_DIR / "tables").mkdir(exist_ok=True)


def generate_table1_monte_carlo(results_df: pd.DataFrame) -> pd.DataFrame:
    """Generate Table 1: Monte Carlo Test Mean, Std, Train Mean, Gen Ratio, N."""
    valid_df = results_df[results_df['error'].isna()].copy()
    
    table_data = []
    for obj in ['gt_score', 'sharpe', 'sortino', 'simple']:
        obj_data = valid_df[valid_df['objective'] == obj]
        table_data.append({
            'Objective': obj.upper(),
            'Test Mean (%)': obj_data['test_return'].mean(),
            'Test Std (%)': obj_data['test_return'].std(),
            'Train Mean (%)': obj_data['train_return'].mean(),
            'Gen Ratio': obj_data['gen_ratio'].mean(),
            'N': len(obj_data)
        })
    
    table1 = pd.DataFrame(table_data)
    table1.to_csv(OUTPUT_DIR / "tables" / "table1_monte_carlo.csv", index=False)
    return table1


def generate_table3_statistical_tests(results_df: pd.DataFrame) -> pd.DataFrame:
    """Generate Table 3: Paired t-test, Wilcoxon, Cohen's d (GT vs baselines)."""
    valid_df = results_df[results_df['error'].isna()].copy()
    
    # Create paired data (match by ticker, strategy, seed)
    gt_data = valid_df[valid_df['objective'] == 'gt_score'].set_index(['ticker', 'strategy', 'seed'])['test_return']
    
    table_data = []
    for baseline in ['sharpe', 'sortino', 'simple']:
        baseline_data = valid_df[valid_df['objective'] == baseline].set_index(['ticker', 'strategy', 'seed'])['test_return']
        
        # Match pairs
        common_idx = gt_data.index.intersection(baseline_data.index)
        gt_matched = gt_data.loc[common_idx]
        baseline_matched = baseline_data.loc[common_idx]
        
        # Compute differences
        differences = gt_matched - baseline_matched
        
        # Paired t-test
        t_stat, p_value_t = stats.ttest_rel(gt_matched, baseline_matched)
        
        # Wilcoxon signed-rank test
        w_stat, p_value_w = stats.wilcoxon(gt_matched, baseline_matched)
        
        # Cohen's d (paired version: mean(diff) / std(diff))
        cohens_d = differences.mean() / differences.std()
        
        table_data.append({
            'Comparison': f'GT vs {baseline.upper()}',
            't-statistic': t_stat,
            'p-value (t-test)': p_value_t,
            'Wilcoxon statistic': w_stat,
            'p-value (Wilcoxon)': p_value_w,
            "Cohen's d": cohens_d,
            'N pairs': len(common_idx)
        })
    
    table3 = pd.DataFrame(table_data)
    table3.to_csv(OUTPUT_DIR / "tables" / "table3_statistical_tests.csv", index=False)
    return table3


def generate_table5_strategy_breakdown(results_df: pd.DataFrame) -> pd.DataFrame:
    """Generate Table 5: Mean test returns by strategy and objective."""
    valid_df = results_df[results_df['error'].isna()].copy()
    
    table_data = []
    for strategy in ['RSI', 'MACD', 'Bollinger']:
        row = {'Strategy': strategy}
        for obj in ['gt_score', 'sharpe', 'sortino', 'simple']:
            obj_strat_data = valid_df[(valid_df['objective'] == obj) & (valid_df['strategy'] == strategy)]
            row[obj.upper()] = obj_strat_data['test_return'].mean()
        table_data.append(row)
    
    table5 = pd.DataFrame(table_data)
    table5.to_csv(OUTPUT_DIR / "tables" / "table5_strategy_breakdown.csv", index=False)
    return table5


def generate_figure1_gen_ratio(results_df: pd.DataFrame):
    """Generate Figure 1: Generalization ratio bar chart."""
    valid_df = results_df[results_df['error'].isna()].copy()
    
    gen_ratios = []
    objectives = []
    for obj in ['gt_score', 'sharpe', 'sortino', 'simple']:
        obj_data = valid_df[valid_df['objective'] == obj]
        gen_ratios.append(obj_data['gen_ratio'].mean())
        objectives.append(obj.upper())
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(objectives, gen_ratios, color=['green', 'blue', 'orange', 'red'], alpha=0.7)
    ax.set_ylabel('Generalization Ratio (Test / Train)', fontsize=12)
    ax.set_xlabel('Objective Function', fontsize=12)
    ax.set_title('Figure 1: Generalization Ratio by Objective (Monte Carlo)', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figures" / "figure1_gen_ratio.png", dpi=300)
    plt.close()


def generate_figure3_transaction_cost(results_df: pd.DataFrame):
    """Generate Figure 3: Transaction cost sensitivity curve."""
    valid_df = results_df[results_df['error'].isna()].copy()
    
    cost_bps_range = np.arange(0, 11, 1)  # 0 to 10 bps
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    for obj in ['gt_score', 'sharpe', 'sortino', 'simple']:
        obj_data = valid_df[valid_df['objective'] == obj]
        
        mean_returns = []
        for cost_bps in cost_bps_range:
            # Adjust test return: subtract (2 * cost_bps/10000 * test_trades) as percentage
            adjusted_returns = obj_data['test_return'] - (2 * cost_bps / 10000 * obj_data['test_trades'])
            mean_returns.append(adjusted_returns.mean())
        
        ax.plot(cost_bps_range, mean_returns, marker='o', label=obj.upper(), linewidth=2)
    
    ax.set_xlabel('Transaction Cost (bps per side)', fontsize=12)
    ax.set_ylabel('Mean Out-of-Sample Return (%)', fontsize=12)
    ax.set_title('Figure 3: Transaction Cost Sensitivity (Monte Carlo)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figures" / "figure3_transaction_cost.png", dpi=300)
    plt.close()


def generate_table2_walkforward(results_df: pd.DataFrame) -> pd.DataFrame:
    """Generate Table 2: Walk-forward Val Mean, Std, Train Mean, Gen Ratio, N."""
    valid_df = results_df[results_df['error'].isna()].copy()
    
    table_data = []
    for obj in ['gt_score', 'sharpe', 'sortino', 'simple']:
        obj_data = valid_df[valid_df['objective'] == obj]
        table_data.append({
            'Objective': obj.upper(),
            'Val Mean (%)': obj_data['val_return'].mean(),
            'Val Std (%)': obj_data['val_return'].std(),
            'Train Mean (%)': obj_data['train_return'].mean(),
            'Gen Ratio': obj_data['gen_ratio'].mean(),
            'N': len(obj_data)
        })
    
    table2 = pd.DataFrame(table_data)
    table2.to_csv(OUTPUT_DIR / "tables" / "table2_walkforward.csv", index=False)
    return table2


def generate_table4_period_breakdown(results_df: pd.DataFrame) -> pd.DataFrame:
    """Generate Table 4: Validation returns by period and objective."""
    valid_df = results_df[results_df['error'].isna()].copy()
    
    periods = sorted(valid_df['val_period'].unique())
    
    table_data = []
    for period in periods:
        period_data = valid_df[valid_df['val_period'] == period]
        row = {'Period': period}
        
        baseline_mean = 0
        baseline_count = 0
        for obj in ['sharpe', 'sortino', 'simple']:
            obj_period = period_data[period_data['objective'] == obj]
            if len(obj_period) > 0:
                baseline_mean += obj_period['val_return'].mean()
                baseline_count += 1
        
        if baseline_count > 0:
            baseline_mean /= baseline_count
        
        for obj in ['gt_score', 'sharpe', 'sortino', 'simple']:
            obj_period = period_data[period_data['objective'] == obj]
            if len(obj_period) > 0:
                row[obj.upper()] = obj_period['val_return'].mean()
            else:
                row[obj.upper()] = np.nan
        
        row['Baseline Avg'] = baseline_mean
        if 'GT_SCORE' in row and not np.isnan(row['GT_SCORE']):
            row['Delta (pp)'] = row['GT_SCORE'] - baseline_mean
        else:
            row['Delta (pp)'] = np.nan
        
        table_data.append(row)
    
    table4 = pd.DataFrame(table_data)
    table4.to_csv(OUTPUT_DIR / "tables" / "table4_period_breakdown.csv", index=False)
    return table4


def generate_figure2_walkforward_gen_ratio(results_df: pd.DataFrame):
    """Generate Figure 2: Generalization ratio by walk-forward split."""
    valid_df = results_df[results_df['error'].isna()].copy()
    
    splits = sorted(valid_df['split_id'].unique())
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    for obj in ['gt_score', 'sharpe', 'sortino', 'simple']:
        gen_ratios = []
        for split_id in splits:
            split_obj_data = valid_df[(valid_df['split_id'] == split_id) & (valid_df['objective'] == obj)]
            if len(split_obj_data) > 0:
                gen_ratios.append(split_obj_data['gen_ratio'].mean())
            else:
                gen_ratios.append(np.nan)
        
        ax.plot(splits, gen_ratios, marker='o', label=obj.upper(), linewidth=2)
    
    ax.set_xlabel('Walk-Forward Split ID', fontsize=12)
    ax.set_ylabel('Generalization Ratio (Val / Train)', fontsize=12)
    ax.set_title('Figure 2: Generalization Ratio by Walk-Forward Split', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figures" / "figure2_walkforward_gen_ratio.png", dpi=300)
    plt.close()
