from pydantic import BaseModel, Field


class Finding(BaseModel):
    title: str
    value: str | None = None
    interpretation: str
    patient_explanation: str
    urgency: str = Field(description="normal, monitor, follow_up, urgent")
    confidence: float = Field(default=0.75, ge=0, le=1)
    source_text: str | None = None


class ReportSummary(BaseModel):
    report_type: str
    report_type_confidence: float = Field(default=0.7, ge=0, le=1)
    patient_name: str | None = None
    report_date: str | None = None
    one_line_summary: str
    technical_summary: str
    patient_friendly_summary: list[str]
    key_findings: list[Finding]
    abnormal_results: list[Finding]
    likely_meaning: list[str]
    recommended_next_steps: list[str]
    questions_for_doctor: list[str]
    red_flags: list[str]
    extracted_entities: dict[str, list[str] | str | None]
    summary_confidence: float = Field(default=0.7, ge=0, le=1)
    estimated_accuracy: float = Field(default=0.7, ge=0, le=1)
    confidence_explanation: str
    disclaimer: str


class AnalyzeResponse(BaseModel):
    status: str
    file_name: str
    content_type: str
    page_count: int
    extraction_method: str
    analysis_engine: str
    extracted_text_preview: str
    summary: ReportSummary
    raw_summary_text: str | None = None
