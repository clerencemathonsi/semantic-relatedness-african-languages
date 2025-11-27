import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import torch

class SemanticRelatednessEvaluator:
    """
    Evaluation for semantic relatedness models.
    """
    
    def __init__(self):
        self.metrics_history = {}
    
    def calculate_metrics(self, predictions, labels):
        """
        Calculate all evaluation metrics.
        """
        predictions = np.array(predictions)
        labels = np.array(labels)
        
        # Ensure predictions are in valid range
        predictions = np.clip(predictions, 1.0, 5.0)
        
        metrics = {}
        
        # Primary metric: Spearman's rank correlation
        metrics['spearman'] = spearmanr(predictions, labels)[0]
        
        # Secondary metrics
        metrics['pearson'] = np.corrcoef(predictions, labels)[0, 1]
        metrics['mae'] = mean_absolute_error(labels, predictions)
        metrics['mse'] = mean_squared_error(labels, predictions)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        
        # Additional statistical metrics
        metrics['std_dev'] = np.std(predictions - labels)
        
        return metrics
    
    def evaluate_model(self, model, tokenizer, test_dataset, lang, method):
        """
        Comprehensive evaluation of a trained model.
        """
        print(f"Evaluating {lang} model ({method})...")
        
        # Move model to appropriate device
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        model.to(device)
        model.eval()
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for example in test_dataset:
                # Tokenize input
                inputs = tokenizer(
                    example['sentence1'],
                    example['sentence2'],
                    padding='max_length',
                    truncation=True,
                    max_length=128,
                    return_tensors='pt'
                )
                
                # Move to device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                # Get prediction - use the simple prediction method
                prediction = model.predict_score(**inputs)
                
                # Extract the tensor from the prediction
                if isinstance(prediction, dict):
                    prediction = prediction['logits']
                
                all_predictions.append(prediction.cpu().numpy())
                all_labels.append(example['score'])
        
        # Convert to numpy arrays
        predictions = np.concatenate(all_predictions)
        labels = np.array(all_labels)
        
        # Calculate metrics
        metrics = self.calculate_metrics(predictions, labels)
        
        # Store results
        key = f"{lang}_{method}"
        self.metrics_history[key] = metrics
        
        print(f"Evaluation completed for {key}")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        return metrics, predictions, labels
    
    def compare_methods(self, results_dict):
        """
        Compare results across different methods and languages.
        """
        comparison_data = []
        
        for (lang, method), metrics in results_dict.items():
            row = {'language': lang, 'method': method}
            row.update(metrics)
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        return comparison_df
    
    def plot_comparison(self, comparison_df, save_path=None):
        """
        Create visualization comparing different methods.
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Semantic Relatedness Model Comparison', fontsize=16)
        
        # Plot 1: Spearman correlation
        sns.barplot(data=comparison_df, x='language', y='spearman', hue='method', ax=axes[0, 0])
        axes[0, 0].set_title('Spearman Correlation')
        axes[0, 0].set_ylabel('Spearman ρ')
        
        # Plot 2: MAE
        sns.barplot(data=comparison_df, x='language', y='mae', hue='method', ax=axes[0, 1])
        axes[0, 1].set_title('Mean Absolute Error')
        axes[0, 1].set_ylabel('MAE')
        
        # Plot 3: Pearson correlation
        sns.barplot(data=comparison_df, x='language', y='pearson', hue='method', ax=axes[1, 0])
        axes[1, 0].set_title('Pearson Correlation')
        axes[1, 0].set_ylabel('Pearson r')
        
        # Plot 4: RMSE
        sns.barplot(data=comparison_df, x='language', y='rmse', hue='method', ax=axes[1, 1])
        axes[1, 1].set_title('Root Mean Square Error')
        axes[1, 1].set_ylabel('RMSE')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Comparison plot saved to {save_path}")
        
        plt.show()
    
    def statistical_significance_test(self, predictions1, predictions2, labels, n_bootstrap=1000):
        """
        Perform bootstrap significance testing between two models.
        """
        # Calculate observed difference in Spearman correlation
        spearman1 = spearmanr(predictions1, labels)[0]
        spearman2 = spearmanr(predictions2, labels)[0]
        observed_diff = spearman1 - spearman2
        
        # Bootstrap sampling
        n_samples = len(labels)
        bootstrap_diffs = []
        
        for _ in range(n_bootstrap):
            # Sample with replacement
            indices = np.random.choice(n_samples, n_samples, replace=True)
            bootstrap_labels = labels[indices]
            bootstrap_pred1 = predictions1[indices]
            bootstrap_pred2 = predictions2[indices]
            
            # Calculate bootstrap difference
            boot_spearman1 = spearmanr(bootstrap_pred1, bootstrap_labels)[0]
            boot_spearman2 = spearmanr(bootstrap_pred2, bootstrap_labels)[0]
            bootstrap_diffs.append(boot_spearman1 - boot_spearman2)
        
        # Calculate p-value
        p_value = np.mean(np.abs(bootstrap_diffs) >= np.abs(observed_diff))
        
        return {
            'observed_difference': observed_diff,
            'p_value': p_value,
            'significant': p_value < 0.05
        }