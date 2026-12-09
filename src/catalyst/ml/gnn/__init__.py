"""Public Catalyst GNN API."""

from .GNN import GNN
from .modules.utils.predict import (
    prediction_kwargs_from_parameters,
    accumulate_predictions_from_parameters,
)
from .tasks import (
    GNNTask,
    VectorChannelAdapter,
    GraphMultiScalarAdapter,
    build_task_model,
    validate_task_batch,
    task_from_parameters,
)

from .modules.models import (
    unwrap_feature_model,
    GNNBuilder,
    GenericGNN,
    EquivariantGNN,
    GNNBuilderPreset,
    GenericGNNPreset,
    PRESETS,
    build_model,
    build_model_from_config,
    build_gnn_builder,
    build_generic_gnn,
    build_equivariant_gnn,
    build_preset,
    build_alignn_model,
    build_mgn_model,
    build_mesh_model,
    build_gated_gcn_model,
    build_gine_model,
    build_edge_conditioned_model,
    build_nnconv_model,
    build_pna_model,
    build_generic_feature_model,
    build_straight_through_model,
)

__all__ = [
    "GNN",
    "unwrap_feature_model",
    "prediction_kwargs_from_parameters",
    "accumulate_predictions_from_parameters",
    "GNNTask",
    "VectorChannelAdapter",
    "GraphMultiScalarAdapter",
    "build_task_model",
    "validate_task_batch",
    "task_from_parameters",
    "GNNBuilder",
    "GenericGNN",
    "EquivariantGNN",
    "GNNBuilderPreset",
    "GenericGNNPreset",
    "PRESETS",
    "build_model",
    "build_model_from_config",
    "build_gnn_builder",
    "build_generic_gnn",
    "build_equivariant_gnn",
    "build_preset",
    "build_alignn_model",
    "build_mgn_model",
    "build_mesh_model",
    "build_gated_gcn_model",
    "build_gine_model",
    "build_edge_conditioned_model",
    "build_nnconv_model",
    "build_pna_model",
    "build_generic_feature_model",
    "build_straight_through_model",
]

from .structured import StructuredNodeTask
__all__ += ["StructuredNodeTask"]
