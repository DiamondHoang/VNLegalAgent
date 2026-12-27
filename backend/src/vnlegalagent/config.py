"""Cấu hình tập trung và giới hạn ngân sách. Mọi cấu hình và bí mật chỉ được đọc qua tệp này."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, PositiveInt, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Limits(BaseModel):
    """Giới hạn ngân sách và độ sâu; mặc định theo docs/architecture_design.tex."""

    requests_per_minute: int = Field(default=24, gt=0)  # trần API là 30, giữ dư an toàn
    input_tokens_per_minute: int = Field(default=16_000, gt=0)  # trần API là 16.000
    max_llm_requests_per_query: int = Field(default=10, gt=0)  # lượt đầu ~4-5 + viết lại + chạy lại
    max_input_tokens: int = Field(default=32_000, gt=0)
    max_input_tokens_long: int = Field(default=32_000, gt=0)  # profile dài, chỉ chạy trên dev
    max_output_tokens: int = Field(default=512, gt=0)
    run_deadline_seconds: int = Field(default=90, gt=0)
    max_relationship_depth: int = Field(default=3, gt=0)
    max_documents: int = Field(default=50, gt=0)
    max_tool_calls: int = Field(default=100, gt=0)
    max_llm_requests_per_run: int = Field(
        default=200, gt=0
    )  # ngân sách một đợt test chuẩn (SC-009)
    eval_top_k: int = Field(default=10, gt=0)  # k của recall@k và nDCG@k khi đánh giá agent
    max_llm_requests_per_selection: int = Field(
        default=600, gt=0
    )  # ngân sách riêng của việc chọn phương án, tách khỏi lượt test chính (FR-043)


#: Hai bộ embedding đã nạp sẵn trong Qdrant (kho đầy đủ). Tên collection là hằng số của code, không cấu hình qua .env.
def gpu_available() -> bool:
    """Có GPU CUDA không (torch hoặc onnxruntime-gpu); thiếu cả hai thư viện tức là không có."""
    try:
        import torch

        if torch.cuda.is_available():
            return True
    except Exception:
        pass
    try:
        import onnxruntime

        return "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    except Exception:
        return False


QDRANT_COLLECTIONS: dict[str, str] = {"v1": "document_chunks_full", "v2": "document_chunks_full_v2"}


class Settings(BaseSettings):
    """Mọi cấu hình triển khai đọc từ `.env` / biến môi trường (xem `.env.example`); không có giá trị mặc định ẩn trong code
    cho kết nối và LLM. Hạn mức ngân sách theo kiến trúc nằm ở `Limits`."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- LLM: chỉ NVIDIA (API tương thích OpenAI), cấu hình qua các biến NVIDIA_*
    nvidia_api_key: SecretStr | None = None
    nvidia_model: str | None = None
    nvidia_base_url: str | None = None
    nvidia_reasoning_effort: str | None = (
        None  # "off" tắt thinking; "low"/"medium"/"high" hoặc rỗng
    )
    nvidia_timeout_seconds: float | None = None  # một request LLM
    nvidia_max_attempts: int | None = None  # số lần thử tối đa mỗi lượt gọi
    nvidia_retry_initial_seconds: float | None = None
    nvidia_retry_max_seconds: float | None = None
    nvidia_retry_jitter_seconds: float | None = None
    nvidia_max_output_tokens: int | None = None
    nvidia_requests_per_minute: int | None = None
    nvidia_agent_timeout_seconds: float | None = None  # agent gọi tool (LangChain)

    postgres_host: str
    postgres_port: int
    postgres_user: str
    postgres_password: SecretStr
    postgres_db: str

    qdrant_url: str

    neo4j_uri: str
    neo4j_user: str
    neo4j_password: SecretStr

    embedding_model_dir: Path | None = (
        None  # thư mục mô hình embedding ONNX (tương đối so với gốc repo hoặc tuyệt đối)
    )
    reranker_model_dir: Path | None = None

    # --- phiên bản embedding dùng khi truy xuất: chọn collection trong QDRANT_COLLECTIONS (cả v1 và v2 đã nạp sẵn)
    embedding_version: Literal["v1", "v2"] = "v2"
    bm25_index_dir: Path | None = None  # chỉ mục BM25 cục bộ (mặc định data/bm25)

    # --- chạy test từng agent (backend/scripts/agents/test_<agent>.py); mọi lựa chọn đều lấy từ .env
    test_concurrency: int = 3  # số câu chạy song song
    test_limit: int | None = None  # chỉ chạy N câu đầu (để trống = cả tập)
    e2e_concurrency: int = Field(
        default=1, ge=1
    )  # số câu e2e chạy song song (1 = tuần tự; gói free hay 429 nên tăng từ từ)
    # chạy tiếp run dở: chạy lại cả câu failed (mặc định chỉ câu error)
    e2e_rerun_failed: bool = False
    query_planning_prompt: Literal["zero_shot_description", "zero_shot_rules", "few_shot"] = (
        "zero_shot_rules"
    )
    legal_document_retrieval_mode: Literal["deterministic", "ladder", "agent"] = "agent"
    hybrid_retrieval_rerank: bool = True  # chỉ có tác dụng khi máy có GPU CUDA (xem rerank_enabled)
    hybrid_retrieval_rerank_top_k: int = (
        200  # số ứng viên sau RRF đưa vào cross-encoder (rerank_pool)
    )
    hybrid_top_k: int = Field(default=20, ge=1)  # số chunk cuối cùng trả ra / đưa vào prompt
    legal_relationship_retrieval_max_depth: int = Field(default=3, gt=0)
    legal_relationship_retrieval_test_depths: tuple[PositiveInt, ...] = (1, 2, 3, 5)

    results_dir: Path = REPO_ROOT / "results"
    dataset_dir: Path = REPO_ROOT / "dataset"
    data_dir: Path = REPO_ROOT / "data"

    limits: Limits = Field(default_factory=Limits)

    @model_validator(mode="after")
    def _check_provider(self) -> Self:
        """Nhà cung cấp đang chọn phải có đủ biến trong .env."""
        need = [
            "api_key",
            "model",
            "base_url",
            "timeout_seconds",
            "max_attempts",
            "retry_initial_seconds",
            "retry_max_seconds",
            "retry_jitter_seconds",
            "requests_per_minute",
            "agent_timeout_seconds",
        ]
        missing = [
            f"NVIDIA_{n.upper()}" for n in need if getattr(self, f"nvidia_{n}") in (None, "")
        ]
        if missing:
            raise ValueError(f"Thiếu cấu hình NVIDIA trong .env: {', '.join(missing)}")
        depths = self.legal_relationship_retrieval_test_depths
        if not depths or len(set(depths)) != len(depths):
            raise ValueError("LEGAL_RELATIONSHIP_RETRIEVAL_TEST_DEPTHS must be nonempty and unique")
        self.limits.max_relationship_depth = self.legal_relationship_retrieval_max_depth
        return self

    @property
    def llm_model(self) -> str:
        """Tên model của nhà cung cấp đang chọn (ghi vào log/kết quả test)."""
        return self.nvidia_model or ""

    @property
    def llm_reasoning_effort(self) -> str | None:
        return self.nvidia_reasoning_effort

    @property
    def llm_api_key(self) -> SecretStr:
        key = self.nvidia_api_key
        assert key is not None  # đã kiểm tra trong _check_provider
        return key

    @property
    def rerank_enabled(self) -> bool:
        """Rerank chỉ chạy khi bật trong .env VÀ có GPU CUDA (trên CPU quá chậm, ~200 giây/câu)."""
        return self.hybrid_retrieval_rerank and gpu_available()

    @property
    def qdrant_collection(self) -> str:
        return QDRANT_COLLECTIONS[self.embedding_version]

    @property
    def postgres_dsn(self) -> str:
        password = self.postgres_password.get_secret_value()
        return (
            f"postgresql://{self.postgres_user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )
