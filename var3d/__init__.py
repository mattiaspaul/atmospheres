"""VAR3D: parallel-trained next-scale prediction for 3D CT synthesis (multi-scale residual FSQ tokeniser + VAR3D)."""
from .tokenizer3d import SCALES3D, FSQTokenizer3D, Tok3DConfig, load_tokenizer3d
from .var3d import VAR3D, GenConfig3D, sample_logits

__all__ = ["SCALES3D", "FSQTokenizer3D", "Tok3DConfig", "load_tokenizer3d", "VAR3D", "GenConfig3D", "sample_logits"]
