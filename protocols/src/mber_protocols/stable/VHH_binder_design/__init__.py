from importlib import import_module

__all__ = ["TemplateModule", "TrajectoryModule", "EvaluationModule"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = import_module("." + name.removesuffix("Module").lower(), __name__)
    globals()[name] = getattr(module, name)
    return globals()[name]
