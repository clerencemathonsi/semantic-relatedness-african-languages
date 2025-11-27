"""
Deep analysis of the experiment results
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_results():
    # Load results
    results = pd.read_csv('./results/detailed_results.csv')
    
    print("DETAILED RESULTS ANALYSIS")
    print("=" * 50)
    
    # Performance by language and method
    print("PERFORMANCE BY LANGUAGE AND METHOD:")
    for lang in ['hau', 'kin']:
        lang_results = results[results['language'] == lang]
        print(f"\n{lang.upper()}:")
        for _, row in lang_results.iterrows():
            print(f"  {row['method']}: Spearman = {row['spearman']:.3f}, MAE = {row['mae']:.3f}")
    
    # LoRA vs Full comparison
    print("LoRA vs FULL FINE-TUNING COMPARISON:")
    for lang in ['hau', 'kin']:
        lang_results = results[results['language'] == lang]
        lora_spearman = lang_results[lang_results['method'] == 'lora']['spearman'].values[0]
        full_spearman = lang_results[lang_results['method'] == 'full']['spearman'].values[0]
        improvement = ((lora_spearman - full_spearman) / full_spearman) * 100
        print(f"  {lang.upper()}: LoRA improves Spearman by {improvement:+.1f}%")
    
    # Create enhanced visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Semantic Relatedness: Comprehensive Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: Spearman correlation
    sns.barplot(data=results, x='language', y='spearman', hue='method', ax=axes[0, 0])
    axes[0, 0].set_title('Spearman Correlation (Primary Metric)')
    axes[0, 0].set_ylabel('Spearman ρ')
    
    # Plot 2: MAE
    sns.barplot(data=results, x='language', y='mae', hue='method', ax=axes[0, 1])
    axes[0, 1].set_title('Mean Absolute Error')
    axes[0, 1].set_ylabel('MAE')
    
    # Plot 3: RMSE
    sns.barplot(data=results, x='language', y='rmse', hue='method', ax=axes[0, 2])
    axes[0, 2].set_title('Root Mean Square Error')
    axes[0, 2].set_ylabel('RMSE')
    
    # Plot 4: Pearson correlation
    sns.barplot(data=results, x='language', y='pearson', hue='method', ax=axes[1, 0])
    axes[1, 0].set_title('Pearson Correlation')
    axes[1, 0].set_ylabel('Pearson r')
    
    # Plot 5: Performance improvement
    improvements = []
    for lang in ['hau', 'kin']:
        lang_results = results[results['language'] == lang]
        lora_spearman = lang_results[lang_results['method'] == 'lora']['spearman'].values[0]
        full_spearman = lang_results[lang_results['method'] == 'full']['spearman'].values[0]
        improvements.append({'language': lang, 'improvement': lora_spearman - full_spearman})
    
    improvements_df = pd.DataFrame(improvements)
    sns.barplot(data=improvements_df, x='language', y='improvement', ax=axes[1, 1])
    axes[1, 1].set_title('LoRA Improvement Over Full Fine-tuning')
    axes[1, 1].set_ylabel('Spearman Improvement')
    axes[1, 1].axhline(0, color='black', linestyle='--')
    
    # Plot 6: Method comparison summary
    methods_summary = results.groupby('method').mean(numeric_only=True).reset_index()
    metrics_to_plot = ['spearman', 'mae', 'rmse']
    methods_summary_melted = methods_summary.melt(id_vars=['method'], value_vars=metrics_to_plot)
    sns.barplot(data=methods_summary_melted, x='variable', y='value', hue='method', ax=axes[1, 2])
    axes[1, 2].set_title('Overall Method Comparison')
    axes[1, 2].set_ylabel('Metric Value')
    axes[1, 2].set_xlabel('Metric')
    
    plt.tight_layout()
    plt.savefig('./results/detailed_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Detailed analysis saved to ./results/detailed_analysis.png")

if __name__ == "__main__":
    analyze_results()