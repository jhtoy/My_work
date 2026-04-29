import torch

from isaaclab.utils.math import quat_from_euler_xyz, quat_from_matrix, combine_frame_transforms,quat_inv, quat_apply, quat_mul, normalize

def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply two quaternions together.

    Args:
        q1: The first quaternion in (w, x, y, z). Shape is (..., 4).
        q2: The second quaternion in (w, x, y, z). Shape is (..., 4).

    Returns:
        The product of the two quaternions in (w, x, y, z). Shape is (..., 4).

    Raises:
        ValueError: Input shapes of ``q1`` and ``q2`` are not matching.
    """
    # check input is correct
    if q1.shape != q2.shape:
        msg = f"Expected input quaternion shape mismatch: {q1.shape} != {q2.shape}."
        raise ValueError(msg)
    # reshape to (N, 4) for multiplication
    shape = q1.shape
    q1 = q1.reshape(-1, 4)
    q2 = q2.reshape(-1, 4)
    # extract components from quaternions
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    # perform multiplication
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)

    return torch.stack([w, x, y, z], dim=-1).view(shape)



# def normalize(x: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
#     """Normalizes a given input tensor to unit length.

#     Args:
#         x: Input tensor of shape (N, dims).
#         eps: A small value to avoid division by zero. Defaults to 1e-9.

#     Returns:
#         Normalized tensor of shape (N, dims).
#     """
#     return x / x.norm(p=2, dim=-1).clamp(min=eps, max=None).unsqueeze(-1)

a = torch.tensor([
    [-1.0000,  0.2149, -1.0000, -0.6473]
], dtype=torch.float32)
b = torch.tensor([[0.8, 0.1, 0.1, 0.1]], dtype=torch.float32)

c = a*b
print(c)
print(normalize(c))
