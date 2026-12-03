# Adaptive Modeling Optimizer (MO) cho Weak Supervision

!!! note "Mục đích dự án"
    Xây dựng module tối ưu hóa gộp nhãn **độc lập miền dữ liệu (domain-agnostic)**, nhận đầu vào là ma trận nhãn rời rạc $\Lambda \in \{-1, 0, \dots, K-1\}^{N \times M}$ bất kỳ và tự động điều chỉnh chiến lược ước lượng xác suất mềm $P \in \mathbb{R}^{N \times K}$.

## Động lực thực tế
<div class="grid cards" markdown>

-   :material-text-short: **Dữ liệu ngắn & Nhiễu**

    ---

    Token viết tắt, không dấu, số lượng lớp lớn ($K \ge 50$) dẫn đến ma trận $\Lambda$ cực thưa (tỷ lệ `Abstain` cao).

-   :material-link-variant: **LFs không độc lập**

    ---

    Các hàm gán nhãn thường dùng chung từ điển hoặc embedding, gây lỗi "đếm đôi" và làm `LabelModel` quá tự tin.

-   :material-chart-bell-curve: **Lớp hiếm (Long-tail)**

    ---

    Ma trận hiệp phương sai ước lượng dễ bị suy biến (ill-conditioned) ở các lớp ít tín hiệu chéo.

</div>

## Kiến trúc tổng thể
```mermaid
flowchart LR
    A[Ma trận nhãn L<br/>N x M] --> B[Matrix Profiler<br/>Đo Sparsity, NMI, Condition Number]
    B --> C{Adaptive Router}
    C -->|Lớp giàu tín hiệu| D[De-correlated LabelModel]
    C -->|Lớp hiếm / thưa| E[Smoothed Majority Vote]
    D & E --> F[Post-hoc Calibrator<br/>Temperature Scaling]
    F --> G[Soft Labels P<br/>Đã hiệu chỉnh ECE]
```
