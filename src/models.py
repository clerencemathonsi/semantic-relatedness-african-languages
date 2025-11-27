import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

class SemanticRelatednessModel(nn.Module):
    """
    Main model for semantic relatedness prediction.
    """
    
    def __init__(self, model_name="Davlan/afro-xlmr-base", use_lora=False, lora_config=None):
        super().__init__()
        
        self.model_name = model_name
        self.use_lora = use_lora
        
        # Load pretrained transformer model
        self.transformer = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Add padding token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Get hidden size for regression head
        hidden_size = self.transformer.config.hidden_size
        
        # Regression head to predict relatedness score (1-5)
        self.regression_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
        
        # Apply LoRA if requested
        if use_lora:
            self._setup_lora(lora_config)
    
    def _setup_lora(self, lora_config=None):
        """Setup LoRA for parameter-efficient fine-tuning."""
        if lora_config is None:
            lora_config = {
                'r': 8,
                'lora_alpha': 16,
                'lora_dropout': 0.1,
                'bias': 'none',
                'task_type': TaskType.FEATURE_EXTRACTION
            }
        
        config = LoraConfig(
            r=lora_config['r'],
            lora_alpha=lora_config['lora_alpha'],
            lora_dropout=lora_config['lora_dropout'],
            bias=lora_config['bias'],
            task_type=lora_config['task_type'],
            target_modules=["query", "value", "key"]
        )
        
        self.transformer = get_peft_model(self.transformer, config)
        print("LoRA applied successfully")
        self.transformer.print_trainable_parameters()
    
    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        """
        Forward pass of the model.
        Hugging Face Trainer passes 'labels' for training and 'score' might be passed during eval.
        """
        # Get transformer outputs
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # CLS token representation as sentence embedding
        if hasattr(self.transformer.config, 'pooler_output') and outputs.pooler_output is not None:
            sentence_embedding = outputs.pooler_output
        else:
            # Mean pooling over sequence length
            sentence_embedding = outputs.last_hidden_state.mean(dim=1)
        
        # Predict relatedness score
        logits = self.regression_head(sentence_embedding)
        logits = logits.squeeze(-1)
        
        # Handle both 'labels' (from Trainer) and 'score' (from our dataset)
        target = labels if labels is not None else kwargs.get('score', None)
        
        # Return in format expected by Hugging Face Trainer
        if target is not None:
            loss_fct = nn.MSELoss()
            loss = loss_fct(logits, target)
            return {"loss": loss, "logits": logits}
        else:
            return {"logits": logits}
    
    def predict_score(self, input_ids, attention_mask):
        """
        Simple prediction method for evaluation.
        """
        with torch.no_grad():
            outputs = self.forward(input_ids=input_ids, attention_mask=attention_mask)
            return outputs["logits"]
    
    def tokenize_texts(self, texts1, texts2, max_length=128):
        """Tokenize sentence pairs for the model."""
        return self.tokenizer(
            texts1,
            texts2,
            padding='max_length',
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )