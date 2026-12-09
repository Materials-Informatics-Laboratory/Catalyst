"""Opt-in structured per-node output contract; no implicit graph pooling.
Works with GNN.train/validate and run_training's epoch loop. Application losses
remain outside Catalyst. Axes other than the node axis are unrestricted.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import torch

@dataclass(frozen=True)
class StructuredNodeTask:
    prediction_axes: dict
    target_axes: dict
    target_key: str = 'targets'
    node_key: str = 'pos'

    def validate(self, prediction, data, return_y=True):
        target=getattr(data,self.target_key) if return_y else None
        n=len(getattr(data,self.node_key))
        for name,values,axes in [('prediction',prediction,self.prediction_axes)]+([('target',target,self.target_axes)] if return_y else []):
            if not isinstance(values,Mapping): raise TypeError(f'{name} must be a named tensor mapping')
            for key,axis in axes.items():
                x=values[key]
                if not torch.is_tensor(x) or x.ndim<=axis or x.shape[axis]!=n: raise ValueError(f'{name}.{key}: expected {n} nodes along axis {axis}')
        return prediction,target,False
