"""Split tasks and calibrate offline group sampling."""

import ast
import json
import math

from .prompting import prompt_hash

_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}


def _canonical_node(node: ast.AST) -> str:
    if isinstance(node, ast.Constant):
        if type(node.value) is not int:
            raise ValueError("Chỉ cho phép literal số nguyên.")
        return str(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        operand = node.operand
        if not (isinstance(operand, ast.Constant) and type(operand.value) is int):
            raise ValueError("Dấu âm chỉ đứng liền trước literal số nguyên.")
        return str(-operand.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        op = _OPS[type(node.op)]
        left, right = _canonical_node(node.left), _canonical_node(node.right)
        if op in ("+", "*"):
            left, right = sorted((left, right))
        return "(" + left + op + right + ")"
    raise ValueError("Toán tử hoặc nút ngoài miền cho phép.")


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        raise ValueError("Biểu thức sai cú pháp.")
    return _canonical_node(tree.body)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    allowed = {"train_pool", "dev", "heldout"}
    heldout_set = set(heldout_families)
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        rid, family = row.get("id"), row.get("family")
        expr, prompt, split = row.get("expr"), row.get("prompt"), row.get("split")
        if not (isinstance(rid, str) and rid):
            raise ValueError("Trường id phải là chuỗi khác rỗng.")
        if not (isinstance(family, str) and family):
            raise ValueError("Trường family phải là chuỗi khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("Trường expr phải là chuỗi.")
        if not isinstance(prompt, list):
            raise ValueError("Trường prompt phải là danh sách message.")
        if split not in allowed:
            raise ValueError("Split phải là train_pool, dev hoặc heldout.")
        if family in heldout_set:
            dest = "heldout"
        elif split in ("train_pool", "dev"):
            dest = split
        else:
            raise ValueError("Họ ngoài held-out phải có split train_pool hoặc dev.")
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append((rid, priority[dest], canonical, dest, row))
    prepared.sort(key=lambda item: (item[0], item[1], item[2]))
    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    for rid, _, _, dest, row in prepared:
        fingerprint = expr_fingerprint(row["expr"])
        prompt_sha = prompt_hash(row["prompt"])
        if rid in seen_ids or prompt_sha in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(rid)
        seen_prompts.add(prompt_sha)
        seen_fingerprints.add(fingerprint)
        result[dest].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or isinstance(G, bool):
        raise ValueError("Không nhận giá trị bool.")
    if not isinstance(p, (int, float)) or not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    return float(p) ** G + float(1.0 - p) ** G


def _passrate_rows(passrates: list[dict]) -> list[dict]:
    rows, seen = [], set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng calibration phải là dict.")
        rid, family, c = row.get("id"), row.get("family"), row.get("c")
        if not (isinstance(rid, str) and rid):
            raise ValueError("Trường id phải là chuỗi khác rỗng.")
        if rid in seen:
            raise ValueError(f"ID trùng trong calibration: {rid}")
        seen.add(rid)
        if not (isinstance(family, str) and family):
            raise ValueError("Trường family phải là chuỗi khác rỗng.")
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError("Trường c phải là int từ 0 đến 8.")
        if "n" in row and row["n"] != 8:
            raise ValueError("Trường n phải bằng 8.")
        rows.append({"id": rid, "family": family, "c": c})
    return rows


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n phải là int không âm.")
    if isinstance(lo, bool) or isinstance(hi, bool) or not isinstance(lo, int) or not isinstance(hi, int):
        raise ValueError("lo và hi phải là int.")
    if not 0 <= lo <= hi <= 8:
        raise ValueError("lo và hi phải thỏa 0 ≤ lo ≤ hi ≤ 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    rows = _passrate_rows(passrates)
    eligible = sorted((row for row in rows if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Số dòng đủ điều kiện nhỏ hơn n.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    groups = {}
    for row in eligible:
        groups.setdefault(row["family"], []).append(row["id"])
    families = sorted(groups)
    cursor = {family: 0 for family in families}
    selected = []
    while len(selected) < n:
        for family in families:
            if cursor[family] < len(groups[family]):
                selected.append(groups[family][cursor[family]])
                cursor[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = {row["id"]: row["c"] for row in _passrate_rows(passrates)}
    if not ids:
        return 0.0
    seen = set()
    total = 0.0
    for rid in ids:
        if rid in seen:
            raise ValueError(f"ID lặp trong danh sách yêu cầu: {rid}")
        seen.add(rid)
        if rid not in by_id:
            raise ValueError(f"Thiếu ID trong calibration: {rid}")
        total += zero_std_prob(by_id[rid] / 8, G)
    return total / len(ids)
