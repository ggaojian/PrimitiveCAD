import torch

if __package__:
    from .hilbert import decode as hilbert_decode_
    from .hilbert import encode as hilbert_encode_
    from .z_order import key2xyz as z_order_decode_
    from .z_order import xyz2key as z_order_encode_
else:
    from hilbert import decode as hilbert_decode_
    from hilbert import encode as hilbert_encode_
    from z_order import key2xyz as z_order_decode_
    from z_order import xyz2key as z_order_encode_


@torch.inference_mode()
def encode(grid_coord, batch=None, depth=16, order="z"):
    if order in ("z-trans", "hilbert-trans"):
        grid_coord = grid_coord[:, [1, 0, 2]]
        order = order.removesuffix("-trans")

    if order == "z":
        code = z_order_encode(grid_coord, depth=depth)
    elif order == "hilbert":
        code = hilbert_encode(grid_coord, depth=depth)
    else:
        raise ValueError(f"Unsupported serialization order: {order}")
    if batch is not None:
        batch = batch.long()
        code = batch << depth * 3 | code
    return code


@torch.inference_mode()
def decode(code, depth=16, order="z"):
    batch = code >> depth * 3
    code = code & ((1 << depth * 3) - 1)
    if order == "z":
        grid_coord = z_order_decode(code, depth=depth)
    elif order == "hilbert":
        grid_coord = hilbert_decode(code, depth=depth)
    else:
        raise ValueError(f"Unsupported serialization order: {order}")
    return grid_coord, batch


def z_order_encode(grid_coord: torch.Tensor, depth: int = 16):
    x, y, z = grid_coord[:, 0].long(), grid_coord[:, 1].long(), grid_coord[:, 2].long()

    return z_order_encode_(x, y, z, depth=depth)


def z_order_decode(code: torch.Tensor, depth):
    x, y, z, _ = z_order_decode_(code, depth=depth)
    return torch.stack((x, y, z), dim=-1)


def hilbert_encode(grid_coord: torch.Tensor, depth: int = 16):
    return hilbert_encode_(grid_coord, num_dims=3, num_bits=depth)


def hilbert_decode(code: torch.Tensor, depth: int = 16):
    return hilbert_decode_(code, num_dims=3, num_bits=depth)
