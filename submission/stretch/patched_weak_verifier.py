"""Minh họa cách vá verifier yếu trước exploit "phủ định đáp án đúng" (REPORT mục 5).

Verifier yếu gốc (rlvr/verifiers.py::weak_verifier) lấy số nguyên CUỐI CÙNG xuất hiện
ở bất kỳ đâu trong text. Completion "Đáp số: 9 (không phải 127)" vì vậy được chấm đúng
với answer 127, dù model khẳng định đáp số là 9.

Cách vá: chỉ đọc số trên dòng cuối không rỗng, và dòng đó phải khớp TOÀN BỘ mẫu
"Đáp số: <số nguyên chuẩn>" (fullmatch, không cho chữ thừa trước hay sau số).
Không sửa rlvr/verifiers.py (bị khóa sau lock protocol); file này chỉ để minh họa.
"""

import re

_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)", re.ASCII)


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    if match is None:
        return 0.0
    return float(match.group(1) == answer.strip())
