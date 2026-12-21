# Adaptive Causal-WS: Gộp nhãn yếu từ hội đồng SLM

!!! note "Mục đích dự án"
    Xây dựng pipeline gộp nhãn yếu **độc lập miền dữ liệu (domain-agnostic)** cho các Labeling Function (LF) là mô hình ngôn ngữ nhỏ (SLM, 3B–8B) chạy cục bộ. Pipeline nhận ma trận nhãn rời rạc $\Lambda \in \{-1, 0, \dots, K-1\}^{N \times M}$ (với $-1$ là `ABSTAIN`) và trả về nhãn mềm đã hiệu chỉnh $P \in \Delta^{K-1}$ cho từng mẫu.

    Chuỗi biến đổi dữ liệu: $\Lambda_{\text{raw}} \xrightarrow{\text{CausalScore Gate}} \Lambda_{\text{causal}} \xrightarrow{\text{Adaptive MO}} P$.

## Ba lỗi mà dự án giải quyết
<div class="grid cards" markdown>

-   :material-alert-decagram: **1. Đồng thuận giả (False Agreement)**

    ---

    Nhiều SLM có dữ liệu tiền huấn luyện tương tự nên cùng bám vào một từ khóa bẫy (*spurious lexical cue*) và bỏ phiếu giống nhau. `LabelModel` chỉ nhìn ma trận $\Lambda$ nên coi đó là đồng thuận đúng, dẫn đến khuếch đại sai số. Đây là lỗi **mới** so với các LF viết tay.

-   :material-chart-bell-curve: **2. Hiệp phương sai suy biến (Ill-conditioned Covariance)**

    ---

    Với số lớp lớn ($K \ge 50$), phân phối đuôi dài và ma trận thưa, các khối hiệp phương sai của lớp hiếm có số điều kiện $\kappa(O)$ tăng vọt, làm bộ giải cố định mất ổn định.

-   :material-link-variant: **3. LFs không độc lập có điều kiện**

    ---

    Các LF dùng chung từ điển, embedding hoặc prompt gây lỗi "đếm đôi", làm nhãn mềm quá tự tin (ECE cao).

</div>

!!! info "Thứ tự nhân quả"
    Lỗi 1 phải được xử lý **trước** lỗi 2 và 3: tín hiệu phản thực không thể khôi phục từ ma trận $\Lambda$, nên phải chặn đồng thuận giả bằng cổng `CausalScore` trước khi ước lượng hiệp phương sai.

## Kiến trúc tổng thể: 3 Stage và 2 điểm vào
```mermaid
flowchart LR
    X["Văn bản gốc X<br/>(Setting S2)"] --> S1["Stage 1: Multi-SLM LFs<br/>experiments/"]
    S1 --> RAW["Λ_raw + rationale spans C_ij<br/>+ P_SLM(ŷ|x)"]
    RAW --> S2["Stage 2: CausalScore Gate<br/>src/causal_gate.py"]
    S2 --> CAUS["Λ_causal<br/>ma trận sạch"]
    W["WRENCH: chỉ có Λ_raw<br/>(Setting S1, không có spans)"] -.->|"S1: bỏ qua gate<br/>Λ_causal = Λ_raw"| CAUS
    CAUS --> PROF
    subgraph S3["Stage 3: Adaptive MO"]
        PROF["profiler.py<br/>sparsity, NMI, κ(O)"] --> ROUT["router.py<br/>tỉa NMI + head/tail"]
        ROUT --> CAL["calibrator.py<br/>Temperature Scaling"]
    end
    CAL --> OUT["Nhãn mềm P (N×K)<br/>đã hiệu chỉnh ECE"]
```

| Stage | Vị trí | Vai trò |
| :--- | :--- | :--- |
| Stage 1 | `experiments/` | Hội đồng SLM cục bộ sinh $\Lambda_{\text{raw}}$, rationale span $C_{ij}$ và xác suất thô $P_{\text{SLM}}(\hat{y}_{ij}\mid x_i)$ |
| Stage 2 | `src/causal_gate.py` | Cổng cứng `CausalScore`: ép phiếu không có nguyên nhân thật về `ABSTAIN` |
| Stage 3 | `src/profiler.py`, `router.py`, `calibrator.py`, `optimizer.py` | Adaptive MO: chẩn đoán ma trận, tỉa LF, rẽ nhánh theo lớp, hiệu chỉnh xác suất |

## Hai kịch bản đầu vào thực nghiệm
!!! abstract "Setting S1 và S2"
    * **S1 (WRENCH):** ma trận $\Lambda_{\text{raw}}$ có sẵn, **không có spans** nên cổng không áp dụng được ($\Lambda_{\text{causal}} = \Lambda_{\text{raw}}$); chỉ chạy Stage 3. Dùng để kiểm tra riêng `HybridRouter` và `Calibrator`.
    * **S2 (văn bản gốc):** chạy đủ Stage 1, 2, 3 trên văn bản $X$. Dùng để kiểm tra cả `CausalScore` Gate lẫn Adaptive MO.

## Điều hướng
* [Giai đoạn 1](phase1-simulation.md): mô phỏng có kiểm soát và Pilot 500 mẫu.
* [Giai đoạn 2](phase2-limitations.md): hai điểm gãy và vì sao các baseline hiện có không đủ.
* [Giai đoạn 3](phase3-optimizer.md): đặc tả 5 module và kế hoạch Ablation 2×2.
* [API & Production](api-deployment.md): ví dụ gọi API cho S1 và S2.