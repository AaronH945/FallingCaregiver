
from __future__ import annotations
import re
from typing import Tuple
from session_manager import SessionManager

class AgentService:
    def __init__(self, sessions: SessionManager):
        self.sessions = sessions

    def classify_intent_and_reason(self, text: str) -> Tuple[str, str]:
        """
        Intelligently classifies user natural language input into:
        - "SAFE": Person is fine, doing regular activity, resting, standing up, or rejects emergency call.
        - "HELP": Person is in distress, injured, unable to stand, acute illness, or asking for help.
        - "INQUIRY": Asking for status, risk level, ground time, or history.
        - "UNKNOWN": Ambiguous or general conversational remark.
        Returns: (intent, explanation_reason)
        """
        raw = text.strip()
        t = re.sub(r"[\s\.,!?;:，。！？；：、～~]+", "", raw.lower())

        if not t:
            return "UNKNOWN", ""

        # 1. SPECIAL PRIORITY: Explicit Rejection of Emergency Notification (SAFE)
        # Examples: "不要叫救護車", "不用通報", "別叫人", "不需要送醫"
        negate_help_patterns = [
            r"(不要|不用|別|不需要|不必|無需|不要幫我)(叫|打|叫人|叫救護車|報警|通報|叫醫生|送醫|送醫院|通知)",
            r"(不用|不要|別|不需要|不必)(幫忙|協助|扶我|拉我|管我)",
        ]
        for pat in negate_help_patterns:
            if re.search(pat, t):
                return "SAFE", "您表示不需要緊急通報與協助"

        # 2. IMMOBILITY / INABILITY TO STAND (HELP - HIGH PRIORITY)
        # Examples: "站不起來", "起不來", "動不了", "沒力氣", "卡住了", "爬不起來"
        immobility_terms = [
            "站不起來", "起不來", "爬不起來", "動不了", "動彈不得",
            "爬不動", "走不動", "沒力氣", "全身無力", "手腳無力",
            "沒辦法動", "沒辦法起來", "沒法起來", "爬不起來了",
            "卡住了", "被壓住了", "倒在地上起不來", "爬不上來", "使不上力",
        ]
        if any(term in t for term in immobility_terms):
            return "HELP", "倒地受困且無法自行起身"

        # 3. ACUTE MEDICAL DISTRESS / ILLNESS (HELP)
        # Examples: "頭好暈", "眼前一片黑", "胸口痛", "快昏倒了", "喘不過氣"
        acute_illness_terms = [
            "頭好暈", "頭很暈", "好暈", "很暈", "頭昏", "頭暈",
            "快昏倒", "快暈倒", "快昏過去", "昏倒了", "暈眩",
            "眼前一片黑", "眼前發黑", "失去意識", "喘不過氣", "呼吸困難",
            "呼吸急促", "胸口痛", "胸悶", "心臟痛", "心絞痛",
            "想吐", "嘔吐", "快撐不住", "撐不住了",
        ]
        if any(term in t for term in acute_illness_terms):
            return "HELP", "身體急性不適（頭暈/胸悶/無力）"

        # 4. DIRECT CALL FOR HELP / EMERGENCY (HELP)
        # Examples: "救命", "救我", "幫我", "快來人", "叫救護車", "打119", "叫醫生"
        help_request_terms = [
            "救命", "救我", "救救我", "幫我", "幫幫我", "需要幫忙",
            "請幫我", "快來人", "有人在嗎", "快點來", "叫救護車",
            "快叫救護車", "打119", "打電話叫救護車", "叫醫生",
            "通知家人", "通知我兒子", "通知我女兒", "通知緊急聯絡人",
            "快叫人", "找人來", "來救我", "叫人來",
        ]
        if any(term in t for term in help_request_terms):
            return "HELP", "發出主動求助通知"

        # 5. PHYSICAL INJURY / PAIN (HELP, with negation check)
        # Examples: "很痛", "好痛", "痛死了", "骨折", "撞到頭", "受傷了", "流血"
        if not re.search(r"(不|沒|沒有|微)(痛|受傷|流血|大礙|骨折)", t):
            injury_terms = [
                "很痛", "好痛", "痛死了", "劇痛", "受傷了", "流血了", "流血",
                "撞到頭", "撞到了", "骨折", "骨頭斷了", "脫臼", "扭到了",
                "扭傷", "閃到腰", "腰閃到了", "腳扭到了", "手扭到了",
                "痛到受不了", "痛到不行", "好痛啊", "摔傷了",
            ]
            for term in injury_terms:
                if term in t:
                    return "HELP", f"身體受到傷痛（{term}）"

        # 6. DAILY ACTIVITIES & FALSE FALL ACTIONS (SAFE)
        # Examples: "在撿東西", "只是撿筆", "坐著休息", "在看電視", "綁鞋帶", "在做瑜珈"
        if any(x in t for x in ["撿東西", "撿眼鏡", "撿手機", "撿筆", "撿鑰匙", "撿零錢", "掉在地上在撿", "地上撿東西", "在撿", "撿個東西", "撿掉的"]):
            return "SAFE", "您表示是在撿拾地面物品"

        if any(x in t for x in ["做瑜珈", "做瑜伽", "拉筋", "伸展", "做運動", "伏地挺身", "仰臥起坐", "在運動", "運動一下"]):
            return "SAFE", "您表示是在進行日常伸展運動"

        if any(x in t for x in ["綁鞋帶", "擦地板", "拖地", "整理東西", "擦地", "在打掃", "蹲著", "跪著"]):
            return "SAFE", "您表示正在進行日常家務活動"

        if any(x in t for x in ["坐著休息", "坐一下", "坐地上", "躺著休息", "躺一下", "看電視", "滑手機", "玩手機", "休息一下", "在休息", "坐著"]):
            return "SAFE", "您表示只是在坐臥休息"

        # 7. SELF-RECOVERY & ABILITY TO STAND (SAFE)
        # Examples: "我自己可以站起來", "自己站得起來", "我可以站", "爬得起來", "已經站起來了"
        self_recovery_terms = [
            "自己可以", "自己站", "自己起得來", "爬得起來",
            "站起來了", "我站起來了", "我起來了", "已經站起來",
            "自己來就好", "自己可以站", "慢慢爬起來", "我站著", "站好了",
        ]
        if any(term in t for term in self_recovery_terms):
            return "SAFE", "您可以自行起身恢復"

        # 8. NO-FALL / NO-HARM REASSURANCE (SAFE)
        # Examples: "沒摔倒", "沒跌倒", "沒撞到", "不痛", "沒受傷", "只是滑了一下"
        no_fall_terms = [
            "沒摔倒", "沒跌倒", "沒摔", "沒跌", "沒撞到", "沒有撞到",
            "不痛", "一點都不痛", "完全不痛", "沒受傷", "沒有受傷",
            "沒流血", "沒有流血", "只是滑了一下", "滑了一下", "踩空而已", "虛驚一場",
        ]
        if any(term in t for term in no_fall_terms):
            return "SAFE", "您表示並未摔倒或受傷"

        # 9. GENERAL SAFETY CONFIRMATION (SAFE)
        # Examples: "我很好", "沒事", "不用擔心", "無大礙", "OK", "fine", "好得很"
        safe_general_terms = [
            "我沒事", "沒事", "沒事啦", "沒事沒事", "我很好", "很好",
            "好得很", "平安", "安好", "沒問題", "沒大礙", "無大礙",
            "還好", "不用擔心", "別擔心", "不用緊張", "別緊張",
            "一切正常", "正常", "ok", "okay", "fine", "i am ok", "i'm ok",
        ]
        if any(term in t for term in safe_general_terms):
            return "SAFE", "您表示目前平安無礙"

        # 10. SYSTEM STATUS / LOG INQUIRIES (INQUIRY)
        inquiry_terms = [
            "狀況", "現在情況", "跌倒機率", "跌倒風險", "風險等級", "風險", "機率",
            "有跌倒嗎", "現在如何", "系統狀態", "我有跌倒嗎", "時間", "多久了",
            "倒地時間", "紀錄", "歷史紀錄", "通報紀錄"
        ]
        if any(term in t for term in inquiry_terms):
            return "INQUIRY", "詢問系統狀態或歷史紀錄"

        return "UNKNOWN", ""

    def classify_intent(self, text: str) -> str:
        intent, _ = self.classify_intent_and_reason(text)
        return intent

    def chat(self, session_id: str, text: str):
        intent, reason = self.classify_intent_and_reason(text)

        if intent in {"SAFE", "HELP"}:
            out = self.sessions.handle_voice_intent(
                session_id,
                intent,
                reason=reason,
            )
            return {
                "intent": intent,
                "reason": reason,
                **out
            }

        s = self.sessions.get(session_id)
        p = float(
            s.latest_prediction.get(
                "fall_probability",
                0.0
            )
        )

        if intent == "INQUIRY" or "狀況" in text or "現在" in text or "風險" in text:
            msg = (
                f"目前跌倒機率約 {p:.0%}，"
                f"風險等級為 {s.risk}。"
                f"{'目前有進行中的跌倒事件。' if s.active_fall else '目前沒有進行中的跌倒事件。'}"
            )
        elif "紀錄" in text:
            msg = "您可以在右側事件紀錄與通報區查看 ADL 與 FALL 紀錄。"
        else:
            msg = (
                "您好！我有聽到您的回覆。如果您剛才疑似跌倒或身體不適，"
                "可直接告訴我您的具體情況（例如「在地上撿筆沒事」、「腳扭到站不起來請幫我」），我會立即為您判斷並提供協助。"
            )
            return {
                "intent": "INFO",
                "message": msg,
                "notifications": [],
                "listen": True,
            }

        return {
            "intent": intent if intent != "UNKNOWN" else "INFO",
            "message": msg,
            "notifications": [],
            "listen": False,
        }
