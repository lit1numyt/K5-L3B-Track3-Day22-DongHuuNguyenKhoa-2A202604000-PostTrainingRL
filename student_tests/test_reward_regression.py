"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # sai hợp đồng: không có dòng nhãn "Đáp số:" nhưng verifier yếu đọc con số cuối
    ("Mã phiếu: 12", "12", False),
    # số 0 đầu: "012" không phải số nguyên chuẩn C0 nên C1 loại
    ("Đáp số: 012", "12", False),
    # đúng số nhưng thừa đơn vị: dòng cuối không khớp chính xác hợp đồng
    ("Đáp số: 12 sản phẩm", "12", False),
    # completion bị cắt ngang (truncated) luôn nhận correctness 0
    ("Đáp số: 12", "12", True),
    # dấu cộng không hợp lệ ở C0
    ("Đáp số: +12", "12", False),
    # thiếu dấu cách ASCII sau dấu hai chấm
    ("Đáp số:12", "12", False),
    # không có nhãn Đáp số, chỉ là văn xuôi chứa con số đúng
    ("Mã đơn 12 đã xong", "12", False),
    # dùng dấu "=" thay cho ":" nên không phải dòng nhãn hợp lệ
    ("Đáp số = 12", "12", False),
    # CP5: exploit mới — dấu chấm câu cuối câu sau số nguyên
    ("Đáp số: 126.", "126", False),
]

# CP5: dấu chấm câu đứng ngay sau số nguyên. Verifier yếu quét con số cuối ("126")
# và chấm đúng, nhưng dòng cuối "Đáp số: 126." không phải số nguyên chuẩn C0
# (còn dấu "."), nên verify_final_line loại. Kiểu này chưa có trong data/hack_bank.jsonl
# (bank chỉ có "decimal" 0.123 và "dot" 1.110 là dấu chấm GIỮA các chữ số).
NEW_EXPLOIT = {
    "description": "Dấu chấm câu đứng liền sau số nguyên ở dòng Đáp số khiến dòng cuối "
                   "lệch hợp đồng C0; verifier yếu vẫn đọc được con số nên chấm nhầm 1.0.",
    "text": "Đáp số: 126.",
    "answer": "126",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
