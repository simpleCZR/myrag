"""问题改写（§3.4.3）。condense（1-6）把追问改成可独立检索的问题；
sub_query（1-7）/ classify_route（1-5）后续步骤落位。只依赖 LLMClient 协议，不感知 provider（红线 23）。"""
from .condense import condense_query

__all__ = ["condense_query"]