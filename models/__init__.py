"""
Model registry. A model is a sub-package `models/<name>/` that exposes

    build(**params) -> torch.nn.Module

and the module must follow ONE interface so the shared trainer can run it:

    forward(mixture)   mixture: complex (B, T)  ->  estimates: complex (B, num_sources, T)

To add a model: create models/<name>/__init__.py with `build`, add configs/<name>.yaml,
then run `python train.py --model <name>`. Nothing else needs to change.
"""
import importlib


def build_model(name, **params):
    try:
        module = importlib.import_module(f"models.{name}")
    except ModuleNotFoundError as e:
        if e.name != f"models.{name}":
            raise                      # a real missing dependency inside the model
        raise ValueError(f"Unknown model '{name}': there is no models/{name}/ package") from None
    return module.build(**params)
