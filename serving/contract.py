"""예측 응답과 알림이 함께 쓰는 약속(판정 이름, 응답 필드). 담당: 김형준 · 쓰는 곳: 박은서(/predict).

판정 이름은 영어 코드로 주고받고, 사람에게 보일 때만 한글 이름을 쓴다.
    RECHECK  재검사  점수가 재검사 기준 점수 이상
    PASS     통과    점수가 기준 점수 미만
    HOLD     보류    입력이 이상하거나 기준 점수가 없어 점수를 믿을 수 없음 → 사람 검사로 넘김

    from serving.contract import PredictResponse, decide
    decision = decide(score, threshold)                 # 입력 이상이면 decide(None, threshold, hold_reason="...")
"""
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Decision(str, Enum):
    RECHECK = "RECHECK"
    PASS = "PASS"
    HOLD = "HOLD"


LABELS = {Decision.RECHECK: "재검사", Decision.PASS: "통과", Decision.HOLD: "보류"}


def decide(score: Optional[float], threshold: Optional[float], hold_reason: Optional[str] = None) -> Decision:
    """점수와 기준 점수로 판정한다. 점수나 기준 점수가 없거나 hold_reason이 있으면 HOLD."""
    if hold_reason or score is None or threshold is None:
        return Decision.HOLD
    return Decision.RECHECK if score >= threshold else Decision.PASS


class PredictResponse(BaseModel):
    """/predict 응답 한 건. 알림(alerts.after_predict)도 이 모양을 그대로 받는다."""
    part_id: str = Field(description="부품 번호(Id)")
    checkpoint: str = Field(description="예측 지점 이름 (bosch_analysis.checkpoints)")
    cutoff: Optional[str] = Field(None, description="이 시각까지의 기록만 썼다")
    score: Optional[float] = Field(None, description="불량 위험 점수, HOLD면 없을 수 있음")
    threshold: Optional[float] = Field(None, description="재검사 기준 점수(상위 5%)")
    decision: Decision
    decision_label: str = ""
    reason: Optional[str] = Field(None, description="HOLD 이유 또는 판정 설명")
    top_features: list[str] = Field(default_factory=list, description="점수를 올린 특징 상위 3개(선택)")
    model_version: Optional[int] = None
    predicted_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def model_post_init(self, _):
        if not self.decision_label:
            self.decision_label = LABELS[self.decision]
