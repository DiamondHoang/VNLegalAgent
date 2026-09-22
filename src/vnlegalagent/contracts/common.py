"""Common types and validation settings for application contracts."""

from typing import Any

from pydantic import BaseModel, ConfigDict


HierarchyPath = dict[str, Any]


class ContractModel(BaseModel):
    """Base for contracts that must reject undocumented fields."""

    model_config = ConfigDict(extra="forbid")
