"""LuePrism PHOTON-Upcycle Package.

Transforms an existing pretrained Transformer into a PHOTON-Native, INT4-QAT-optimized model via:
  1. Compression-Aware Self-Distillation (KL(Full-KV Teacher || PHOTON-Compressed Student))
  2. AWQ-Aware Asymmetric INT4 Quantization-Aware LoRA (STE QAT-LoRA)
  3. Joint PhotonKVAdapter + Weight Merge Export ready for 1-Graph Native PHOTON inference
"""

from lueprism.upcycle.chimera_surgery import ChimeraSurgeryReport, apply_chimera_full_surgery
from lueprism.upcycle.mla_surgery import MLASurgeryReport, apply_mla_kv_surgery
from lueprism.upcycle.omega_distill import OmegaDistillConfig, run_omega_distillation
from lueprism.upcycle.photon_upcycler import UpcycleConfig, UpcycleReport, upcycle_to_photon_model
from lueprism.upcycle.qat_lora import QATLoRALinear, inject_qat_lora, merge_and_unload_qat_lora
from lueprism.upcycle.self_evolve import OnlineSelfEvolveBuffer

__all__ = [
    "QATLoRALinear",
    "inject_qat_lora",
    "merge_and_unload_qat_lora",
    "UpcycleConfig",
    "UpcycleReport",
    "upcycle_to_photon_model",
    "MLASurgeryReport",
    "apply_mla_kv_surgery",
    "ChimeraSurgeryReport",
    "apply_chimera_full_surgery",
    "OmegaDistillConfig",
    "run_omega_distillation",
    "OnlineSelfEvolveBuffer",
]
