"""
Main script to run the complete semantic relatedness experiment.
Updated for SemRel2024 directory structure with fixed imports.
"""

import sys
import os

# Add the src directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
sys.path.insert(0, src_dir)

# Now import from src
from data_loader import SemRelDataLoader
from models import SemanticRelatednessModel
from training import SemanticRelatednessTrainer, tokenize_datasets
from evaluation import SemanticRelatednessEvaluator

def main():
    """
    Run the complete semantic relatedness experiment with SemRel2024 data.
    """
    print("Starting Semantic Relatedness Experiment with SemRel2024 Data")
    print("=" * 60)
    
    # Step 1: Load and prepare data
    print("Step 1: Loading data from SemRel2024...")
    data_loader = SemRelDataLoader(data_dir="./SemRel2024")
    data_loader.load_semrel_data()
    
    # Explore the loaded data
    for lang in data_loader.languages:
        data_loader.explore_dataset(lang)
    
    # Get splits (using dev as validation)
    splits = data_loader.get_splits(use_dev_as_val=True)
    
    # Step 2: Initialize components
    evaluator = SemanticRelatednessEvaluator()
    all_results = {}
    
    # Languages and methods to test
    languages = ['hau', 'kin']
    methods = ['full', 'lora']
    
    # Step 3: Run experiments for each language and method
    for lang in languages:
        if lang not in splits:
            print(f"No data available for {lang}, skipping...")
            continue
            
        for method in methods:
            print(f"Training {lang} with {method} fine-tuning...")
            
            # Initialize model
            use_lora = (method == 'lora')
            model = SemanticRelatednessModel(
                model_name="Davlan/afro-xlmr-base",
                use_lora=use_lora
            )
            
            # Tokenize datasets - using train and val splits
            tokenized_data = tokenize_datasets(
                {lang: {'train': splits[lang]['train'], 'test': splits[lang]['val']}}, 
                model.tokenizer
            )
            
            # Initialize trainer
            trainer_obj = SemanticRelatednessTrainer(model, model.tokenizer)
            
            # Train model (using val for evaluation during training)
            trainer = trainer_obj.train(
                train_dataset=tokenized_data[lang]['train'],
                eval_dataset=tokenized_data[lang]['test'],
                lang=lang,
                method=method,
                output_dir="./results"
            )
            
            # Final evaluation on test set
            print(f"Final evaluation on test set for {lang}...")
            test_metrics, predictions, labels = evaluator.evaluate_model(
                model=model,
                tokenizer=model.tokenizer,
                test_dataset=splits[lang]['test'],
                lang=lang,
                method=method
            )
            
            # Store results
            all_results[(lang, method)] = test_metrics
    
    # Step 4: Analyze and compare results
    print("Step 4: Analyzing results...")
    if all_results:
        comparison_df = evaluator.compare_methods(all_results)
        
        # Display results
        print("\n" + "=" * 60)
        print("FINAL RESULTS COMPARISON (Test Set)")
        print("=" * 60)
        print(comparison_df.round(4))
        
        # Create visualization
        evaluator.plot_comparison(comparison_df, save_path="./results/model_comparison.png")
        
        # Save detailed results
        comparison_df.to_csv("./results/detailed_results.csv", index=False)
        print("\n Results saved to ./results/")
        
        # Print best method for each language
        print("\n BEST METHODS PER LANGUAGE:")
        print("-" * 40)
        for lang in languages:
            lang_results = comparison_df[comparison_df['language'] == lang]
            if not lang_results.empty:
                best_idx = lang_results['spearman'].idxmax()
                best_method = lang_results.loc[best_idx, 'method']
                best_spearman = lang_results.loc[best_idx, 'spearman']
                print(f"{lang.upper()}: {best_method} (Spearman: {best_spearman:.3f})")
    else:
        print("No results to analyze - check if data was loaded properly")
    
    print("\nExperiment completed!")

if __name__ == "__main__":
    main()