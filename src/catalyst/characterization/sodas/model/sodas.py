import numpy as np
import torch

from ....graph.graph import Generic_Graph_Data, Atomic_Graph_Data
from ....ml.utils.pooling_algorithms import scatter_

class SODAS():
    def __init__(self, mod, ls_mod,pooling='mean'):
        super().__init__()

        self.model = mod
        self.model.eval()
        self.dim_model = ls_mod
        self.preprocess = None
        self.pooling = pooling

    def generate_gnn_latent_space(self, parameters, loader, global_data=True):
        print("Performing graph encodings...")

        device = parameters["device_dict"]["device"]

        total_batches = []

        with torch.inference_mode():
            for data in loader:
                data = data.to(device, non_blocking=True)
                preds = self.model(data)

                if isinstance(data, Atomic_Graph_Data):
                    entity_names = ("x_atm", "x_bnd", "x_ang")
                elif isinstance(data, Generic_Graph_Data):
                    entity_names = ("node_G", "node_A", "edge_A")
                else:
                    raise TypeError(f"Unsupported graph data type: {type(data)}")

                # Infer the number of entity orders actually returned by the
                # decoder, not by loader.follow_batch alone. The decoder may
                # emit angles when follow_batch omitted them; silently pooling
                # with the wrong-length batch vector corrupts the graph states.
                primary = entity_names[:2]
                lengths = []
                batches = []
                for name in primary:
                    features = getattr(data, name, None)
                    ownership = getattr(data, name + "_batch", None)
                    if features is None or ownership is None:
                        raise ValueError(
                            f"SODAS requires {name} and {name}_batch; "
                            f"set DataLoader(follow_batch={list(primary)!r})."
                        )
                    lengths.append(int(features.shape[0]))
                    batches.append(ownership)

                primary_count = sum(lengths)
                decoded_count = int(preds.shape[0])
                third_name = entity_names[2]
                third = getattr(data, third_name, None)
                third_count = int(third.shape[0]) if third is not None else 0
                if decoded_count == primary_count + third_count and third_count > 0:
                    third_batch = getattr(data, third_name + "_batch", None)
                    if third_batch is None:
                        raise ValueError(
                            f"SODAS decoded {third_count} {third_name} entities, but "
                            f"{third_name}_batch is missing. Include {third_name!r} "
                            "in DataLoader(follow_batch=...)."
                        )
                    batches.append(third_batch)
                elif decoded_count != primary_count:
                    raise ValueError(
                        "SODAS decoder/entity count mismatch: "
                        f"decoded={decoded_count}, primary={primary_count}, "
                        f"optional {third_name}={third_count}."
                    )

                batch_vec = torch.cat(batches, dim=0)
                if batch_vec.numel() != decoded_count:
                    raise ValueError(
                        f"SODAS pooling count mismatch: {decoded_count} decoded "
                        f"entities vs {batch_vec.numel()} ownership labels."
                    )

                if global_data:
                    rp = scatter_(preds, batch_vec, dim=0, reduce=self.pooling)
                else:
                    rp = scatter_(preds, batch_vec, dim=0)

                total_batches.append(rp.detach().cpu())

        return torch.cat(total_batches, dim=0).numpy()

    def fit_preprocess(self, data):
        print("Performing graph preprocessing...")
        from sklearn import preprocessing
        self.preprocess = preprocessing.StandardScaler().fit(data)

    def fit_dim_red(self, data, preprocess_data=True):
        print("Performing latent space conversion...")

        if preprocess_data:
            if self.preprocess is None:
                raise RuntimeError(
                    "preprocess_data=True, but fit_preprocess() has not been called."
                )
            data = self.preprocess.transform(data)

        self.dim_model.fit(data)

    def project_data(self, data, preprocess_data=True):
        print("Performing projections...")

        if preprocess_data:
            if self.preprocess is None:
                raise RuntimeError(
                    "preprocess_data=True, but fit_preprocess() has not been called."
                )
            data = self.preprocess.transform(data)

        return self.dim_model.transform(data)

















