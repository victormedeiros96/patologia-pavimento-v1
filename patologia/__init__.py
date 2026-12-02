"""Pacote de inferência de patologias em pavimento.

Exporta o pipeline principal e a versão do pacote.
"""

from .pipeline import Detection, PatologiaPipeline, suppress_contained

__all__ = ["PatologiaPipeline", "Detection", "suppress_contained"]
__version__ = "1.0.0"
