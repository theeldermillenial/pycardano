import os
from functools import partial
from inspect import isclass
from typing import Any, Dict

import typeguard

# https://github.com/python/typing/issues/182#issuecomment-199532520
JsonDict = Dict[str, Any]


def typechecked(func=None, *args, **kwargs):
    if os.getenv("PYCARDANO_NO_TYPE_CHECK", "False").lower() in ("true", "1"):
        if func is None:
            return partial(typechecked, *args, **kwargs)
        return func
    if isclass(func):
        # typeguard instruments every annotated method of a decorated class and does
        # not honour ``@typeguard_ignore`` in that mode. Put the methods marked with
        # it back un-instrumented, so hot paths (``to_primitive``, ``from_cbor``) can
        # opt out of per-call checks.
        ignored = {
            name: attr
            for name, attr in vars(func).items()
            if getattr(getattr(attr, "__func__", attr), "__no_type_check__", False)
        }
        result = typeguard.typechecked(func, *args, **kwargs)
        for name, attr in ignored.items():
            setattr(func, name, attr)
        return result
    return typeguard.typechecked(func, *args, **kwargs)


def check_type(*args, **kwargs):
    if os.getenv("PYCARDANO_NO_TYPE_CHECK", "False").lower() in ("true", "1"):
        return None
    return typeguard.check_type(*args, **kwargs)
