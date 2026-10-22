"""Đặt ``src/`` lên sys.path cho toàn bộ test.

Dự án không có pyproject.toml, không cài gói ở chế độ editable, không có file
.pth nào trỏ tới ``src``. Nghĩa là ``import vnlegalagent`` trong test chỉ chạy
được khi người gõ lệnh đã tự đặt PYTHONPATH — và một shell mới là mất. Khi mất
thì **toàn bộ** module test đều đỏ cùng một lỗi ModuleNotFoundError, trông hệt
như vừa làm hỏng cả dự án.

pytest nạp file này trước khi thu thập test, nên chỉ cần ``python -m pytest``
là đủ, không phải nhớ đặt biến môi trường nữa. Thêm đường dẫn là thao tác bình
thường (idempotent): ai đã đặt sẵn PYTHONPATH thì ở đây không đổi gì cả.

Đây là file dùng chung cho test của mọi thành viên. Nó chỉ THÊM một đường dẫn,
không đổi hành vi nào khác; nếu nhóm muốn thay bằng pyproject.toml + cài
editable thì bỏ file này đi.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"

if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
