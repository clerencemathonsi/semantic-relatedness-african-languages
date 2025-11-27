import torch
from transformers import TrainingArguments, Trainer, EarlyStoppingCallback
import numpy as np
import os

try:
    from evaluation import SemanticRelatednessEvaluator
except ImportError:
    from .evaluation import SemanticRelatednessEvaluator

class SemanticRelatednessTrainer:
    """
    Handles training and evaluation of semantic relatedness models.
    """
    
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.evaluator = SemanticRelatednessEvaluator()
    
    def compute_metrics(self, eval_pred):
        """
        Compute metrics for evaluation during training.
        """
        print("Computing metrics...")  # Debug line
        
        predictions, labels = eval_pred
        
        # Handle different prediction formats
        if isinstance(predictions, tuple):
            predictions = predictions[0]  # Take the first element if it's a tuple
        
        # Convert to numpy arrays and ensure proper shape
        predictions = np.array(predictions)
        labels = np.array(labels)
        
        # Ensure predictions are in reasonable range
        predictions = np.clip(predictions, 1.0, 5.0)
        
        # Calculate metrics
        metrics = self.evaluator.calculate_metrics(predictions, labels)
        
        # Prefix with 'eval_' for Trainer compatibility
        prefixed_metrics = {f"eval_{k}": v for k, v in metrics.items()}
        
        print(f"📊 Metrics computed: {prefixed_metrics}")  # Debug line
        return prefixed_metrics
    
    def prepare_training_args(self, output_dir, learning_rate=2e-5, use_lora=False):
        """
        Prepare training arguments compatible with different Transformers versions.
        """
        # Adjust learning rate for LoRA
        if use_lora:
            learning_rate = 5e-4
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Base training arguments
        training_args_dict = {
            'output_dir': output_dir,
            'learning_rate': learning_rate,
            'per_device_train_batch_size': 8,
            'per_device_eval_batch_size': 16,
            'num_train_epochs': 10,
            'weight_decay': 0.01,
            'warmup_ratio': 0.1,
            
            # Evaluation
            'eval_strategy': "epoch",
            'save_strategy': "epoch", 
            'load_best_model_at_end': True,
            'metric_for_best_model': "eval_spearman",
            'greater_is_better': True,
            
            # Logging
            'logging_dir': f"{output_dir}/logs",
            'logging_steps': 50,
            'report_to': [],
            
            # settings
            'save_total_limit': 2,
            'seed': 42,
            'data_seed': 42,
            'dataloader_pin_memory': False,
            'remove_unused_columns': False,
        }
        
        # Handle MPS (Apple Silicon)
        if torch.backends.mps.is_available():
            training_args_dict['dataloader_pin_memory'] = False
        
        try:
            training_args = TrainingArguments(**training_args_dict)
        except TypeError as e:
            # Fallback for parameter name changes
            if 'eval_strategy' in str(e):
                training_args_dict['evaluation_strategy'] = training_args_dict.pop('eval_strategy')
                training_args = TrainingArguments(**training_args_dict)
            else:
                raise e
        
        return training_args
    
    def train(self, train_dataset, eval_dataset, lang, method="full", output_dir="./results"):
        """
        Train the model with better error handling.
        """
        print(f"Training {lang} model with {method} fine-tuning...")
        
        # Create output directory
        run_output_dir = f"{output_dir}/{lang}_{method}"
        os.makedirs(run_output_dir, exist_ok=True)
        
        # Prepare training arguments
        training_args = self.prepare_training_args(
            output_dir=run_output_dir,
            use_lora=(method == "lora")
        )
        
        # Debug: Print dataset info
        print(f"Train dataset: {len(train_dataset)} samples")
        print(f"Eval dataset: {len(eval_dataset)} samples")
        
        # Test compute_metrics before training
        try:
            print("Testing compute_metrics function...")
            # Create dummy data to test metrics
            dummy_predictions = np.array([2.0, 3.0, 4.0])
            dummy_labels = np.array([2.5, 3.5, 4.5])
            test_metrics = self.compute_metrics((dummy_predictions, dummy_labels))
            print(f"compute_metrics test passed: {test_metrics}")
        except Exception as e:
            print(f"compute_metrics test failed: {e}")
            return None
        
        # Create trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            compute_metrics=self.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )
        
        # Start training
        print(f"Starting training for {lang}...")
        try:
            trainer.train()
            
            # Save the model
            trainer.save_model()
            print(f"✅ Model saved to {run_output_dir}")
            
            return trainer
            
        except Exception as e:
            print(f"Training failed: {e}")
            import traceback
            traceback.print_exc()
            return None

def tokenize_datasets(datasets, tokenizer, max_length=128):
    """
    Tokenize datasets for training.
    """
    def tokenize_function(examples):
        # Ensure we have the required columns
        if 'sentence1' not in examples or 'sentence2' not in examples:
            raise ValueError("Missing required columns: sentence1 or sentence2")
        
        tokenized = tokenizer(
            examples['sentence1'],
            examples['sentence2'],
            padding='max_length',
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        
        # Added labels for training (Hugging Face expects 'labels' not 'score')
        tokenized['labels'] = examples['score']
        return tokenized
    
    tokenized_datasets = {}
    
    for lang, splits in datasets.items():
        tokenized_datasets[lang] = {}
        for split_name, split_data in splits.items():
            print(f"Tokenizing {lang} {split_name}...")
            # Remove only the text columns, keep score which we rename to labels
            columns_to_remove = ['sentence1', 'sentence2']
            tokenized_datasets[lang][split_name] = split_data.map(
                tokenize_function,
                batched=True,
                remove_columns=columns_to_remove
            )
    
    return tokenized_datasets