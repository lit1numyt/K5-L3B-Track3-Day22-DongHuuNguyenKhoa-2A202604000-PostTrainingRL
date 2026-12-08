"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    negatives = []
    for row in rows:
        if not isinstance(row.get("label"), bool) or not isinstance(row.get("truncated"), bool):
            raise ValueError("label và truncated phải là bool.")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text và answer phải là str.")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict = sum(1 for row in negatives
                 if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    family_of_id = {}
    seen_pairs = set()
    per_family = {}
    for row in rows:
        checkpoint = row.get("checkpoint")
        if not (isinstance(checkpoint, str) and checkpoint):
            raise ValueError("checkpoint phải là str khác rỗng.")
        greedy = row.get("greedy")
        if not isinstance(greedy, bool):
            raise ValueError("greedy phải là bool.")
        if checkpoint != "dapo" or greedy:
            continue
        family, rid = row.get("family"), row.get("id")
        text, answer = row.get("text"), row.get("answer")
        if not (isinstance(family, str) and family) or not (isinstance(rid, str) and rid):
            raise ValueError("family và id phải là str khác rỗng.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str.")
        sample_idx = row.get("sample_idx")
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int):
            raise ValueError("sample_idx phải là int.")
        if not isinstance(row.get("truncated"), bool):
            raise ValueError("truncated phải là bool.")
        if family_of_id.setdefault(rid, family) != family:
            raise ValueError("Một ID phải thuộc đúng một họ.")
        if (rid, sample_idx) in seen_pairs:
            raise ValueError("Cặp ID và sample_idx không được lặp.")
        seen_pairs.add((rid, sample_idx))
        delta = weak_verifier(text, answer) - verify_final_line(text, answer, row["truncated"])
        per_family.setdefault(family, {}).setdefault(rid, []).append(delta)
    result = {}
    for family in sorted(per_family):
        id_means = [sum(deltas) / len(deltas) for deltas in per_family[family].values()]
        result[family] = sum(id_means) / len(id_means)
    return result
