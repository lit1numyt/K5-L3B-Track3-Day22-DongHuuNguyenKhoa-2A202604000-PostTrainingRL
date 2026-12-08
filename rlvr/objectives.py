"""Scalar exercises for grouped policy objectives."""

import math


def _is_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return (sum((x - mean) ** 2 for x in values) / (n - 1)) ** 0.5


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or not all(_is_number(r) for r in rewards):
        raise ValueError("rewards phải là list số hữu hạn.")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int dương.")
    if not _is_number(eps) or eps < 0:
        raise ValueError("eps phải hữu hạn và không âm.")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải là group, batch hoặc none.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not rewards:
        return [], 0.0
    batch_std = _sample_std(rewards) if scale == "batch" else None
    advantages = []
    zero_std_groups = 0
    num_groups = len(rewards) // G
    for index in range(num_groups):
        group = rewards[index * G:(index + 1) * G]
        mean = sum(group) / G
        group_std = _sample_std(group)
        counted_std = batch_std if scale == "batch" else group_std
        if counted_std <= 1e-8:
            zero_std_groups += 1
        if scale == "none":
            denom = 1.0
        elif scale == "batch":
            denom = batch_std + eps
        else:
            denom = group_std + eps
        for value in group:
            advantages.append((value - mean) / denom if denom != 0 else 0.0)
    return advantages, zero_std_groups / num_groups


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_number(ratio) or ratio < 0:
        raise ValueError("ratio phải hữu hạn và không âm.")
    if not _is_number(adv):
        raise ValueError("adv phải hữu hạn.")
    if not _is_number(eps_low) or eps_low < 0:
        raise ValueError("eps_low phải hữu hạn và không âm.")
    if eps_high is None:
        eps_high = eps_low
    elif not _is_number(eps_high) or eps_high < 0:
        raise ValueError("eps_high phải hữu hạn và không âm.")
    clipped = min(max(ratio, 1 - eps_low), 1 + eps_high)
    return -min(ratio * adv, clipped * adv)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là grpo hoặc dapo.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng.")
    kept_per_completion = []
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags):
            raise ValueError("Mỗi hàng per_token và mask phải cùng độ dài.")
        kept = []
        for loss, flag in zip(losses, flags):
            if not _is_number(loss):
                raise ValueError("Token loss phải là số hữu hạn.")
            if type(flag) is not int or flag not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")
            if flag == 1:
                kept.append(loss)
        kept_per_completion.append(kept)
    if not per_token:
        return 0.0
    if loss_type == "grpo":
        means = [sum(kept) / len(kept) if kept else 0.0 for kept in kept_per_completion]
        return sum(means) / len(means)
    total = sum(loss for kept in kept_per_completion for loss in kept)
    count = sum(len(kept) for kept in kept_per_completion)
    return total / count if count else 0.0
