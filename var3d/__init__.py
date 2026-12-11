# Copyright (C) 2026 Mattias Heinrich (University of Luebeck)
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VAR3D-Commercial
#
# This file is part of VAR3D and is dual-licensed: you may use it under the terms of the GNU Affero General
# Public License v3.0 (see LICENSE) or under a separate commercial licence (see LICENSE-COMMERCIAL.md).

"""VAR3D: parallel-trained next-scale prediction for 3D CT synthesis (multi-scale residual FSQ tokeniser + VAR3D)."""
from .tokenizer3d import SCALES3D, FSQTokenizer3D, Tok3DConfig, load_tokenizer3d
from .var3d import VAR3D, GenConfig3D, sample_logits

__all__ = ["SCALES3D", "FSQTokenizer3D", "Tok3DConfig", "load_tokenizer3d", "VAR3D", "GenConfig3D", "sample_logits"]
