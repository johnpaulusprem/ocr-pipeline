"""
NLP model loading and management module
"""

import torch
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForTokenClassification,
    AutoModelForSequenceClassification
)
import spacy
from sentence_transformers import SentenceTransformer
import logging
from typing import Dict, Any, Optional
import gc

from exceptions import ModelLoadException
from ..core.config import config

logger = logging.getLogger(__name__)

class ModelManager:
    """Manages loading and caching of NLP models"""
    
    _instance = None
    _models = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._models:
            self.config = config.nlp
            self.device = 0 if self.config.use_gpu and torch.cuda.is_available() else -1
            self._load_models()
    
    def _load_models(self):
        """Load all required NLP models"""
        logger.info("Loading NLP models...")
        
        try:
            # Load BioBERT for NER
            self._load_ner_model()
            
            # Load Clinical BERT for classification
            self._load_classifier_model()
            
            # Load sentence transformer
            self._load_embeddings_model()
            
            # Load SpaCy model
            self._load_spacy_model()
            
            logger.info("All models loaded successfully")
            
        except Exception as e:
            logger.error(f"Model loading failed: {str(e)}")
            self._load_fallback_models()
    
    def _load_ner_model(self):
        """Load Named Entity Recognition model"""
        try:
            logger.info(f"Loading NER model: {self.config.ner_model}")
            
            self._models['ner'] = pipeline(
                "ner",
                model=self.config.ner_model,
                aggregation_strategy="simple",
                device=self.device
            )
            
            # Also load tokenizer separately for advanced use
            self._models['ner_tokenizer'] = AutoTokenizer.from_pretrained(
                self.config.ner_model
            )
            
        except Exception as e:
            logger.error(f"Failed to load NER model: {str(e)}")
            raise ModelLoadException(f"NER model loading failed: {str(e)}")
    
    def _load_classifier_model(self):
        """Load document classification model"""
        try:
            logger.info(f"Loading classifier model: {self.config.classifier_model}")
            
            self._models['classifier'] = pipeline(
                "text-classification",
                model=self.config.classifier_model,
                device=self.device
            )
            
        except Exception as e:
            logger.error(f"Failed to load classifier model: {str(e)}")
            # Use a lighter model as fallback
            self._models['classifier'] = pipeline(
                "text-classification",
                model="distilbert-base-uncased",
                device=self.device
            )
    
    def _load_embeddings_model(self):
        """Load sentence embeddings model"""
        try:
            logger.info(f"Loading embeddings model: {self.config.embeddings_model}")
            
            self._models['embedder'] = SentenceTransformer(
                self.config.embeddings_model
            )
            
            if self.device >= 0:
                self._models['embedder'].to('cuda')
            
        except Exception as e:
            logger.error(f"Failed to load embeddings model: {str(e)}")
            # Use a lighter model as fallback
            self._models['embedder'] = SentenceTransformer(
                'all-MiniLM-L6-v2'
            )
    
    def _load_spacy_model(self):
        """Load SpaCy model for medical NLP"""
        try:
            logger.info(f"Loading SpaCy model: {self.config.spacy_model}")
            
            # Try to load ScispaCy model
            self._models['spacy'] = spacy.load(self.config.spacy_model)
            
            # Add additional pipelines if available
            try:
                # Add entity linker for UMLS
                self._models['spacy'].add_pipe(
                    "scispacy_linker",
                    config={"resolve_abbreviations": True, "linker_name": "umls"}
                )
            except (ImportError, OSError, ValueError) as e:
                logger.warning(f"Could not add UMLS entity linker: {e}")
            
        except Exception as e:
            logger.error(f"Failed to load SpaCy model: {str(e)}")
            # Fallback to standard SpaCy model
            try:
                self._models['spacy'] = spacy.load("en_core_web_sm")
            except (ImportError, OSError, IOError) as e:
                logger.error(f"No SpaCy model available: {e}")
    
    def _load_fallback_models(self):
        """Load lightweight fallback models"""
        logger.info("Loading fallback models...")
        
        try:
            # Minimal BERT model
            self._models['ner'] = pipeline(
                "ner",
                model="dslim/bert-base-NER",
                device=self.device
            )
            
            # Basic classifier
            self._models['classifier'] = pipeline(
                "text-classification",
                model="distilbert-base-uncased",
                device=self.device
            )
            
            # Lightweight embedder
            self._models['embedder'] = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Basic SpaCy
            self._models['spacy'] = spacy.load("en_core_web_sm")
            
        except Exception as e:
            raise ModelLoadException(f"Failed to load even fallback models: {str(e)}")
    
    def get_model(self, model_name: str) -> Any:
        """
        Get a loaded model by name
        
        Args:
            model_name: Name of the model to retrieve
            
        Returns:
            Loaded model object
        """
        if model_name not in self._models:
            raise ValueError(f"Model '{model_name}' not loaded")
        
        return self._models[model_name]
    
    def load_custom_model(self, model_name: str, model_path: str, model_type: str):
        """
        Load a custom model
        
        Args:
            model_name: Name to register the model under
            model_path: Path or HuggingFace model ID
            model_type: Type of model (ner, classification, etc.)
        """
        try:
            if model_type == 'ner':
                model = pipeline("ner", model=model_path, device=self.device)
            elif model_type == 'classification':
                model = pipeline("text-classification", model=model_path, device=self.device)
            elif model_type == 'embeddings':
                model = SentenceTransformer(model_path)
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            self._models[model_name] = model
            logger.info(f"Loaded custom model '{model_name}' from {model_path}")
            
        except Exception as e:
            raise ModelLoadException(f"Failed to load custom model: {str(e)}")
    
    def unload_model(self, model_name: str):
        """
        Unload a model to free memory
        
        Args:
            model_name: Name of the model to unload
        """
        if model_name in self._models:
            del self._models[model_name]
            gc.collect()
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info(f"Unloaded model '{model_name}'")
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get memory usage of loaded models"""
        memory_usage = {}
        
        for name, model in self._models.items():
            if hasattr(model, 'model'):
                # For pipeline objects
                if hasattr(model.model, 'num_parameters'):
                    params = model.model.num_parameters()
                    # Rough estimate: 4 bytes per parameter
                    memory_mb = (params * 4) / (1024 * 1024)
                    memory_usage[name] = memory_mb
            elif hasattr(model, 'get_sentence_embedding_dimension'):
                # For sentence transformers
                dim = model.get_sentence_embedding_dimension()
                # Rough estimate based on dimension
                memory_mb = (dim * 1000000 * 4) / (1024 * 1024)
                memory_usage[name] = memory_mb
        
        return memory_usage
    
    @property
    def available_models(self) -> list:
        """Get list of loaded models"""
        return list(self._models.keys())

# Global model manager instance
model_manager = ModelManager()