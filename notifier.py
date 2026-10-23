
from __future__ import annotations
from datetime import datetime, timezone

class DemoNotifier:
    """
    DEMO ONLY.

    No real SMS is sent.
    No real phone call is made.
    No real 119 report is submitted.

    These actions are only rendered in the Web UI.
    """

    def __init__(self):
        self.history = []

    def simulate(
        self,
        session_id: str,
        level: str,
        reason: str,
        image: str | None = None,
        visual_judgment: str | None = None,
        fall_probability: float | None = None,
    ):
        now = datetime.now(timezone.utc).isoformat()
        fall_pct_str = f"（跌倒判定機率：{fall_probability * 100:.1f}%）" if fall_probability is not None else ""

        actions = [
            {
                "session_id": session_id,
                "type": "SIMULATED_SMS",
                "target": "緊急聯絡人",
                "message": f"跌倒警示：{reason}{fall_pct_str}",
                "image": image,
                "visual_judgment": visual_judgment,
                "fall_probability": fall_probability,
                "created_at": now,
            },
            {
                "session_id": session_id,
                "type": "SIMULATED_PHONE_CALL",
                "target": "緊急聯絡人",
                "message": "模擬電話通知，不會真的撥號。",
                "created_at": now,
            },
        ]

        if level in {"HIGH", "EMERGENCY"}:
            report_msg = (
                f"模擬 119 通報：20秒無回應，AI 視覺初步研判有人倒臥於地面{fall_pct_str}。"
                if visual_judgment
                else "模擬 119 通報，不會真的送出通報。"
            )
            actions.append({
                "session_id": session_id,
                "type": "SIMULATED_119_REPORT",
                "target": "119",
                "message": report_msg,
                "image": image,
                "visual_judgment": visual_judgment,
                "fall_probability": fall_probability,
                "created_at": now,
            })

        self.history.extend(actions)
        return actions
