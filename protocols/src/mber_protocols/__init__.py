from importlib import import_module

__all__ = ["VHH_binder_design"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = import_module(f".stable.{name}", __name__)
    globals()[name] = module
    return module
