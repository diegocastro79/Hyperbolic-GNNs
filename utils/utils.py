from __future__ import annotations

import importlib
from operator import itemgetter


def import_from_module_by_str(name: str):
    """
    We assume the structure:
        mod1.mod2. (...) .class
        or
        mod1.mod2. (...) .attribute
    """
    components = name.split(".")
    mod = ""
    for comp in components[:-1]:
        mod += comp+"."
    mod = mod[:-1]
    module = importlib.import_module(mod)
    return getattr(module, components[-1])


def slice_list_by_indices(input_list: list, inds_list: list[int] | tuple[int]):
    return list(itemgetter(*inds_list)(input_list))
