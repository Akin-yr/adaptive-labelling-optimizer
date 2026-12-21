# Giai đoạn 2: Phân tích điểm gãy & Giới hạn toán học

!!! abstract "Mục tiêu cốt lõi"
    Định lượng hóa hai điểm gãy khiến các bộ gộp nhãn hiện có thất bại khi LF là SLM, và giải thích vì sao **cả hai** baseline (Snorkel v0.9 Matrix Completion và Heuristic MO của Snorkel 2017) đều không đủ khi hai lỗi xảy ra đồng thời.

## Breaking Point 1: Đồng thuận giả (False Agreement)

Gọi $S$ là một đặc trưng bẫy (từ khóa) mà nhiều LF cùng dùng: $\lambda_j(x) = f(S(x))$ với $j \in J_S$. Các LF này đồng thuận **bất cứ khi nào** $S$ xuất hiện, dù nhãn đúng hay sai.

* Các bộ gộp nhãn không giám sát ước lượng độ chính xác từ mức đồng thuận. Cụm LF bám từ khóa bẫy vì thế được **thưởng**: độ chính xác ước lượng bị thổi phồng, và nhãn mềm sai trở nên tự tin.
* Đây là lỗi về **khả năng định danh (identifiability)**, không phải nhiễu lấy mẫu: tăng lượng dữ liệu chưa gán nhãn không giúp được, vì thông tin còn thiếu (dự đoán có thực sự phụ thuộc vào bằng chứng được nêu hay không) không nằm trong $\Lambda$.
* Hệ quả: tín hiệu cần thiết là **ngoại sinh** với $\Lambda$, nên phải đến từ can thiệp lên văn bản (`CausalScore`), không thể từ bất kỳ hàm nào của ma trận phiếu.

## Breaking Point 2: Hiệp phương sai suy biến & thưa ở lớp hiếm

Với $K$ lớn và nhãn lệch đuôi dài, các khối của ma trận trùng lặp $O$ và hiệp phương sai quan sát $\hat{\Sigma}_O$ được ước lượng từ rất ít mẫu đồng gán nhãn. Các LF tương quan làm khối này gần suy biến.

* **Số điều kiện:** $\kappa(O) = \sigma_{\max}(O) / \sigma_{\min}(O)$ tăng vọt, phép nghịch đảo khuếch đại nhiễu.
* **Hạng:** với biểu diễn one-hot (kể cả abstain), chiều quan sát $d_O \approx M \cdot K$ và cần $N > d_O$. Điều này cần nhưng chưa đủ: cột chỉ báo của lớp hiếm gần như hằng nên phương sai bằng 0 dù $N$ lớn.
* **Định danh & dấu:** nghiệm dạng đóng cần ít nhất 3 LF độc lập có điều kiện cùng bỏ phiếu cho một lớp; sai số cỡ $N^{-1/2}$ có thể làm đảo dấu một hiệp phương sai dương nhỏ, khiến nghiệm vô nghĩa.

## Vì sao hai baseline đều thất bại khi gặp cả hai lỗi

| | Snorkel v0.9 (Matrix Completion, độc lập có điều kiện) | Snorkel 2017 Heuristic MO |
| :--- | :--- | :--- |
| **Cách hoạt động** | Một bộ giải cố định cho mọi lớp | Chọn giữa Majority Vote và mô hình sinh theo chặn trên *modeling advantage*, chọn các cặp tương quan cần mô hình hóa bằng pseudolikelihood phạt $\ell_1$ |
| **BP1: đồng thuận giả** | Coi cụm bám từ khóa bẫy là nhiều bằng chứng độc lập, đếm đôi và tự tin sai | Có thể nối các LF tương quan bằng cạnh phụ thuộc, nên giảm đếm đôi, nhưng cụm vẫn chỉ bị gộp thành *một phiếu đồng thuận sai*; nếu cụm chiếm đa số thì vẫn thắng, và quyết định chỉ dựa trên $\Lambda$ nên không biết cụm đó sai |
| **BP2: lớp hiếm** | Nghịch đảo ma trận gần suy biến, hiệu năng lớp hiếm sụp đổ | Quyết định toàn cục (một lựa chọn cho cả ma trận), không rẽ nhánh theo lớp; ước lượng cấu trúc với $\ell_1$ trên $M \cdot K$ chỉ báo thưa không ổn định, và ngưỡng "điểm khuỷu" kém tin cậy ở mật độ thấp |
| **Chi phí** | Thấp | Học cấu trúc đầy đủ cỡ bậc hai theo số LF |

!!! danger "Tại sao kết hợp hai lỗi lại tệ hơn tổng hai lỗi"
    Cổng lọc đồng thuận giả làm ma trận **thưa hơn** (nhiều phiếu bị đưa về `ABSTAIN`), tức làm BP2 nặng thêm. Ngược lại, một bộ gộp thích nghi nhưng không có cổng sẽ tối ưu cấu trúc trên bằng chứng đã nhiễm đồng thuận giả (thống kê NMI và overlap bị làm sai lệch, có thể giữ lại đúng cụm bám bẫy). Hai thành phần vì vậy phải được thiết kế cùng nhau, theo thứ tự: **Gate trước, Adaptive MO sau**. Thứ tự đảo (MO trước, Gate sau) là một đối chứng trong Ablation.

!!! note "Trạng thái kiểm chứng"
    Các nhận định về hai baseline ở trên là phân tích lý thuyết, cần được xác nhận bằng stress test và Ablation 2×2 (xem [Giai đoạn 3](phase3-optimizer.md)). Baseline 2017 được tái hiện ở mức logic quyết định, xem phần giả định ở đó.

## Các kịch bản Stress-Test

<div class="grid cards" markdown>

-   :material-alert-decagram: **0. Cụm LF bám từ khóa bẫy**

    ---

    Thay đổi `shortcut_prob` $\in [0.1, 0.4]$ và $\lvert J_S \rvert \in \{2, 3\}$. Đo `false_agreement_rate` và độ chính xác của từng bộ gộp khi cụm bẫy chiếm đa số.

-   :material-vector-link: **1. Độ tương quan cặp ($\rho \in [0.5, 0.95]$)**

    ---

    Giả lập 2–3 LF dùng chung từ điển để đo mức tăng của lỗi **quá tự tin** khi vi phạm giả định độc lập có điều kiện.

-   :material-matrix: **2. Độ thưa & số lớp lớn ($K \in [10, 100]$)**

    ---

    Theo dõi sự bùng nổ của **số điều kiện $\kappa(O)$** khi các lớp hiếm thiếu tín hiệu chồng lấn.

-   :material-help-circle-outline: **3. Phân biệt Abstain (`-1`) và lớp `None`**

    ---

    Đánh giá sai lệch phân phối xác suất khi mẫu thực tế nằm ngoài danh mục. Lưu ý: cổng `CausalScore` tạo thêm abstain, nên `ABSTAIN` có nghĩa "không đủ bằng chứng", không phải "ngoài danh mục".

</div>

## Nhật ký thí nghiệm
!!! info "Trạng thái hiện tại"
    Chưa có dữ liệu chạy thực nghiệm. Biểu đồ điểm gãy và bảng số liệu sẽ được cập nhật sau khi hoàn thành `experiments/stress_test.py` và `experiments/mo_2017_baseline.py`.