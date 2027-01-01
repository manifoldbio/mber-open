"""Keep runtime and accelerator imports independent of Biopython."""

__all__ = ["RegionSpec", "parse_region", "HotspotSpec"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import regions

    value = getattr(regions, name)
    globals()[name] = value
    return value
