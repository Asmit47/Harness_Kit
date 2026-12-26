"""Receipt shared by action dispatch and confirmation."""

from typing import Literal

from .runtime import Schema


class ActionReceipt(Schema):
    action_id: str
    tool: str
    status: Literal["succeeded", "rejected", "unknown", "skipped"]
    observation: str = ""
