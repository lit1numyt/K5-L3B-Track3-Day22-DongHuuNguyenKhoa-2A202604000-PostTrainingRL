"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    for value in (n, c, k):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("n, c, k phải là int, không nhận bool.")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Cần 1 ≤ k ≤ n và 0 ≤ c ≤ n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng.")
    for rid in ids:
        if not (isinstance(rid, str) and rid):
            raise ValueError("ID phải là str khác rỗng.")
        if not _finite_number(a[rid]) or not _finite_number(b[rid]):
            raise ValueError("a và b phải chứa số hữu hạn.")
        if not (isinstance(families[rid], str) and families[rid]):
            raise ValueError("families phải chứa tên họ str khác rỗng.")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("iters phải là int dương.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed phải là int.")
    delta = {rid: a[rid] - b[rid] for rid in ids}
    groups = {}
    for rid, family in families.items():
        groups.setdefault(family, []).append(rid)
    ordered = [(family, sorted(groups[family])) for family in sorted(groups)]
    total = len(delta)
    point = sum(delta.values()) / total
    rng = random.Random(seed)
    round_means = []
    for _ in range(iters):
        accrued = 0.0
        for _family, members in ordered:
            m = len(members)
            for _ in range(m):
                accrued += delta[members[rng.randrange(m)]]
        round_means.append(accrued / total)
    round_means.sort()
    lo = round_means[math.ceil(0.025 * iters) - 1]
    hi = round_means[math.ceil(0.975 * iters) - 1]
    return point, lo, hi


def _check_row(row: dict):
    for key in ("checkpoint", "family", "id"):
        if not (isinstance(row.get(key), str) and row[key]):
            raise ValueError(f"Trường {key} phải là str khác rỗng.")
    sample_idx = row.get("sample_idx")
    if isinstance(sample_idx, bool) or not isinstance(sample_idx, int) or sample_idx < 0:
        raise ValueError("sample_idx phải là int không âm.")
    for key in ("greedy", "formatted", "truncated"):
        if not isinstance(row.get(key), bool):
            raise ValueError(f"Trường {key} phải là bool.")
    correct = row.get("correct")
    if isinstance(correct, bool) or not isinstance(correct, int) or correct not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1.")
    length = row.get("length")
    if isinstance(length, bool) or not isinstance(length, int) or length < 0:
        raise ValueError("length phải là int không âm.")


def _metrics_for(pairs: list[dict], ks) -> dict:
    result = {}
    for k in ks:
        values = [pass_at_k(len(pair["normal"]), sum(r["correct"] for r in pair["normal"]), k)
                  for pair in pairs]
        result[f"pass_at_{k}"] = sum(values) / len(values)
    greedy_rows = [pair["greedy"] for pair in pairs]
    result["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
    rows = [r for pair in pairs for r in pair["rows"]]
    result["format_rate"] = sum(1 for r in rows if r["formatted"]) / len(rows)
    result["truncation_rate"] = sum(1 for r in rows if r["truncated"]) / len(rows)
    result["mean_length"] = sum(r["length"] for r in rows) / len(rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    ks = list(k_list)
    if not ks or len(set(ks)) != len(ks) or any(
            isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("k_list phải là dãy int dương duy nhất.")
    if not rows:
        return {}
    pairs = {}
    for row in rows:
        _check_row(row)
        key = (row["checkpoint"], row["id"])
        pair = pairs.setdefault(key, {"family": row["family"], "normal": [],
                                      "greedy": None, "indices": set(), "rows": []})
        if pair["family"] != row["family"]:
            raise ValueError("Mỗi cặp checkpoint và id phải có đúng một họ.")
        if row["sample_idx"] in pair["indices"]:
            raise ValueError("sample_idx trùng trong một cặp.")
        pair["indices"].add(row["sample_idx"])
        pair["rows"].append(row)
        if row["greedy"]:
            if pair["greedy"] is not None:
                raise ValueError("Mỗi cặp phải có đúng một greedy.")
            pair["greedy"] = row
        else:
            pair["normal"].append(row)
    for pair in pairs.values():
        if pair["greedy"] is None:
            raise ValueError("Mỗi cặp phải có đúng một greedy.")
        if not pair["normal"]:
            raise ValueError("Mỗi cặp phải có ít nhất một mẫu thường.")
    min_normal = min(len(pair["normal"]) for pair in pairs.values())
    if any(k > min_normal for k in ks):
        raise ValueError("k vượt quá số mẫu thường của một cặp.")
    summaries = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        selected = [pair for key, pair in pairs.items() if key[0] == checkpoint]
        summary = _metrics_for(selected, ks)
        families = sorted({pair["family"] for pair in selected})
        summary["by_family"] = {
            family: _metrics_for([pair for pair in selected if pair["family"] == family], ks)
            for family in families}
        summaries[checkpoint] = summary
    return summaries
