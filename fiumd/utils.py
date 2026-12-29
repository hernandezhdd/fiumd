import torch

def minimum_image_(delta: torch.Tensor, box: torch.Tensor, offset: torch.Tensor,
                   nonperiodic: torch.Tensor = None) -> torch.Tensor:
    """
    Wrap relative vectors into the minimum image of an orthorhombic box, in place.

    This is the single place where FiuMD applies periodic boundary conditions to
    relative vectors (pair list and bonded terms).

    Parameters
    ----------
    delta : torch.Tensor, shape (..., 3)
        Relative vectors r_a - r_b; modified in place.
    box : torch.Tensor, broadcastable to delta
        Box side lengths for each vector, e.g. ensemble.box[term_to_system].
        Non-periodic systems have a box of zeros.
    offset : torch.Tensor, same shape as delta
        Preallocated work buffer.
    nonperiodic : torch.Tensor of bool, broadcastable to delta, optional
        True for vectors of non-periodic systems, which are left unchanged.
        Pass None when every system is periodic (no extra work).

    Returns
    -------
    delta
    """
    offset.copy_(delta)
    offset.div_(box)
    offset.round_()
    offset.mul_(box)
    if nonperiodic is not None:
        offset.masked_fill_(nonperiodic, 0.0)   # box = 0 gives inf/nan above; no shift
    delta.sub_(offset)
    return delta


def attrs_info(module):
    import inspect
    import torch.nn as nn

    print("=== Attributes ===\n")

    attrs = [
        attr for attr in dir(module)
        if not attr.startswith("_") and not callable(getattr(module, attr))
        # if not callable(getattr(module, attr))
    ]
    attrs.sort()
    max_attr_len = max((len(attr) for attr in attrs), default=0)

    for attr in attrs:
        value = getattr(module, attr)
        attr_fmt = attr.ljust(max_attr_len)

        if isinstance(value, torch.Tensor):
            print(f"{attr_fmt} : Tensor | shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device}")
        elif isinstance(value, (list, tuple)):
            preview = f"{type(value).__name__} | length={len(value)}"
            if len(value) > 0:
                first = value[0]
                if isinstance(first, torch.Tensor):
                    preview += f", element[0]: shape={tuple(first.shape)}, dtype={first.dtype}"
                else:
                    preview += f", element[0]: type={type(first).__name__}"
            print(f"{attr_fmt} : {preview}")
        elif isinstance(value, dict):
            keys_preview = list(value.keys())[:5]
            suffix = "..." if len(value) > 5 else ""
            print(f"{attr_fmt} : Dict | keys={keys_preview}{suffix}")
        elif isinstance(value, nn.ModuleList):
            print(f"{attr_fmt} : ModuleList | length={len(value)}")
        else:
            print(f"{attr_fmt} : {type(value).__name__} | {value}")
            
                
def methods_info(module):
    import inspect
    import torch.nn as nn

    print("\n=== Public Methods ===")
    print("\n• Inherits all methods from nn.Module (e.g., `.to()`, `.eval()`, etc.)")

    cls = module.__class__
    base_methods = set(dir(nn.Module))
    own_methods = [
        (name, getattr(module, name))
        for name in dir(module)
        if not name.startswith("_")
        and callable(getattr(module, name))
        and name not in base_methods
    ]

    if not own_methods:
        print("  (none)")
    else:
        for name, method in sorted(own_methods):
            try:
                sig_obj = inspect.signature(method)
                params = str(sig_obj).split("->")[0].strip()
                return_ann = sig_obj.return_annotation
                return_str = ""
                if return_ann is not inspect.Signature.empty:
                    return_str = f"-> {return_ann}"
            except Exception:
                params = "(...)"
                return_str = ""
        
            doc = inspect.getdoc(method)
            doc_summary = doc.splitlines()[0] if doc else ""
            if len(doc_summary) > 80:
                doc_summary = doc_summary[:77] + "..."
        
            print(f"\n• {name}{params}")
            if return_str:
                print(f"    Returns{return_str}")
            if doc_summary:
                print(f"    {doc_summary}")

