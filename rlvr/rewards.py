"""Conversational reward callbacks for TRL."""

from .verifiers import parse_final_line, verify_final_line


def _contents(completions) -> list[str]:
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    texts = []
    for completion in completions:
        if not isinstance(completion, list) or not completion:
            raise ValueError("Mỗi completion phải là list message khác rỗng.")
        message = completion[0]
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Message đầu phải có content kiểu str.")
        texts.append(message["content"])
    return texts


def _validate_token_lists(completion_ids):
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list các list token ID.")
    for ids in completion_ids:
        if not isinstance(ids, list):
            raise ValueError("Mỗi completion_ids phải là list token ID.")
        for token in ids:
            if isinstance(token, bool) or not isinstance(token, int) or token < 0:
                raise ValueError("Token ID phải là int không âm, không nhận bool.")


def _eos_set(kwargs) -> set:
    eos = set()
    single = kwargs.get("eos_token_id")
    if single is not None:
        eos.add(single)
    many = kwargs.get("eos_token_ids")
    if many:
        eos.update(many)
    for value in eos:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("EOS token phải là int không âm.")
    return eos


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    texts = _contents(completions)
    if not isinstance(answer, list) or len(answer) != len(texts):
        raise ValueError("answer phải cùng độ dài với completions.")
    _validate_token_lists(completion_ids)
    if len(completion_ids) != len(texts):
        raise ValueError("completion_ids phải cùng độ dài với completions.")
    max_len = kwargs.get("max_len", 128)
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    eos = _eos_set(kwargs)
    scores = []
    for text, ans, ids in zip(texts, answer, completion_ids):
        truncated = len(ids) >= max_len and eos.isdisjoint(ids)
        scores.append(float(verify_final_line(text, ans, truncated)))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in _contents(completions)]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if isinstance(cache, bool) or not isinstance(cache, int) or not 1 <= cache <= max_len:
        raise ValueError("cache phải là int với 1 ≤ cache ≤ max_len.")
    _validate_token_lists(completion_ids)
    start = max_len - cache
    penalties = []
    for ids in completion_ids:
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length < max_len:
            penalties.append((start - length) / cache)
        else:
            penalties.append(-1.0)
    return penalties
