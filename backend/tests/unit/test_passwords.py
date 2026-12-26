"""密码散列：往返、错密码、库里的散列格式坏掉、同一密码两次散列不同。"""

from app.core.services.passwords import hash_password, verify_password

PASSWORD = "一个足够长的明文密码"


def test_hash_and_verify_round_trip():
    hashed = hash_password(PASSWORD)
    assert hashed != PASSWORD and hashed.startswith("$2b$")
    assert verify_password(PASSWORD, hashed)


def test_wrong_password_and_broken_hash_are_rejected():
    hashed = hash_password(PASSWORD)
    assert not verify_password(PASSWORD + "x", hashed)
    assert not verify_password(PASSWORD, "not-a-bcrypt-hash")      # 不抛异常，只返回 False


def test_same_password_hashes_differ():
    first, second = hash_password(PASSWORD), hash_password(PASSWORD)
    assert first != second
    assert verify_password(PASSWORD, first) and verify_password(PASSWORD, second)
