"""Model compression utilities (pruning and bottleneck)."""

from nightmarenet.compression.pruning import (
    BottleneckWrapper as BottleneckWrapper,
)
from nightmarenet.compression.pruning import (
    MagnitudePruner as MagnitudePruner,
)
from nightmarenet.compression.pruning import (
    apply_bottleneck_to_model as apply_bottleneck_to_model,
)
from nightmarenet.compression.pruning import (
    count_dense_parameters as count_dense_parameters,
)
from nightmarenet.compression.pruning import (
    create_reduced_distilbert_student as create_reduced_distilbert_student,
)

__all__ = [
    "MagnitudePruner",
    "BottleneckWrapper",
    "apply_bottleneck_to_model",
    "count_dense_parameters",
    "create_reduced_distilbert_student",
]
