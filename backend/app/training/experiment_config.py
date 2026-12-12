"""
Training & Customization Scaffold (kept strictly separate from pretrained inference).
Provides structured configuration schemas for future LoRA/QLoRA fine-tuning,
custom datasets, training experiments, checkpoint management, and evaluation.
"""

from typing import Optional, List, Literal
from pydantic import BaseModel, Field


class LoRAConfig(BaseModel):
    enabled: bool = True
    r: int = Field(default=16, ge=4, le=128)
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = Field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    quantization: Literal["none", "4bit", "8bit"] = "none"


class DatasetConfig(BaseModel):
    dataset_path: str
    format: Literal["jsonl", "parquet", "alpaca", "chatml"] = "jsonl"
    max_seq_length: int = 1024
    validation_split: float = 0.1


class TrainingExperimentConfig(BaseModel):
    experiment_name: str
    base_model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    output_checkpoint_dir: str = "./checkpoints"
    epochs: int = 3
    learning_rate: float = 2e-4
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    dataset: Optional[DatasetConfig] = None
