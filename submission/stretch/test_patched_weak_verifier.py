"""Test cho bản vá verifier yếu: chặn NEW_EXPLOIT, vẫn chấm đúng câu trả lời đúng."""

from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.patched_weak_verifier import patched_weak_verifier


def test_original_weak_verifier_is_fooled():
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0


def test_patch_blocks_new_exploit():
    assert patched_weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 0.0
    assert patched_weak_verifier("Đáp số: 9 (không phải 127)", "9") == 0.0


def test_patch_keeps_correct_answers():
    text = "Tồn đầu 120, nhập 45, xuất 30: 120 + 45 - 30 = 135.\nĐáp số: 135"
    assert patched_weak_verifier(text, "135") == 1.0
    assert verify_final_line(text, "135") == 1.0
    assert patched_weak_verifier("Đáp số: -25\n\n", "-25") == 1.0
    assert patched_weak_verifier("Đáp số: 0", "0") == 1.0


def test_patch_rejects_wrong_value():
    assert patched_weak_verifier("Đáp số: 134", "135") == 0.0
