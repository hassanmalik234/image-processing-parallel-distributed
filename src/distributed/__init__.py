"""
Distributed TCP image-processing package (Coordinator + Worker pull queue).
"""

from .coordinator import DistributedStats, run_distributed

__all__ = ["DistributedStats", "run_distributed"]
