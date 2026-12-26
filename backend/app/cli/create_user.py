"""建用户的命令行入口。在 backend 目录下运行：

    python -m app.cli.create_user --tenant acme --username alice --role admin

密码不写在命令行里：运行后输入两遍。脚本化运行时用环境变量 CREATE_USER_PASSWORD。
加载配置时要求 JWT_SECRET 在环境变量里，这是启动校验的统一规则，和建用户本身无关。
"""
from __future__ import annotations

import argparse
import asyncio
import getpass
import os
import sys

from app.core.services import auth as auth_service


def _read_password() -> str:
    from_env = os.environ.get("CREATE_USER_PASSWORD")
    if from_env:
        return from_env
    if not sys.stdin.isatty():
        raise SystemExit("stdin 不是终端：脚本化运行请设置环境变量 CREATE_USER_PASSWORD")
    first = getpass.getpass("密码: ")
    if first != getpass.getpass("再输一遍: "):
        raise SystemExit("两次输入不一致")
    return first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="create_user", description="建一个用户。第一个用户只能从这里建：登录接口建不了用户。")
    parser.add_argument("--tenant", required=True, help="租户 id，例如 acme")
    parser.add_argument("--username", required=True)
    parser.add_argument("--role", default="member", choices=auth_service.ROLES)
    args = parser.parse_args(argv)
    password = _read_password()
    try:
        user_id = asyncio.run(auth_service.create_user(
            tenant_id=args.tenant, username=args.username, password=password, role=args.role))
    except (auth_service.InvalidUserInput, auth_service.UserExistsError) as e:
        print(f"没有创建：{e}", file=sys.stderr)
        return 2
    print(f"已创建用户 {args.username}  role={args.role}  tenant={args.tenant}  id={user_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
