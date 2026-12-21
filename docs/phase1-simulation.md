# Giai đoạn 1: Mô phỏng có kiểm soát & Pilot 500 mẫu

!!! abstract "Mục tiêu"
    Hai việc, theo thứ tự: (1) dựng môi trường mô phỏng khép kín để tái hiện hành vi của các baseline khi có **đồng thuận giả** và **lớp hiếm**; (2) chạy Pilot 500 mẫu thật để kiểm chứng giả thuyết phản thực của `CausalScore` trước khi đầu tư vào toàn bộ benchmark. Mọi lần chạy được ghi qua MLflow.

## Danh sách đầu việc
- [x] **P1.1:** Khởi tạo cấu trúc repo GitHub & hệ thống tài liệu chia tab (`mkdocs`).
- [ ] **P1.2:** Viết bộ sinh ma trận giả lập `experiments/sim_baseline.py` (xem bên dưới).
- [ ] **P1.3:** Chạy baseline `MajorityLabelVoter` và `Snorkel v0.9 LabelModel` (Matrix Completion, giả định độc lập có điều kiện).
- [ ] **P1.4:** Bật theo dõi MLflow (`sqlite:///mlflow.db`) và ghi bộ chỉ số chuẩn.
- [ ] **P1.5:** Pilot 500 mẫu: kiểm chứng giả thuyết phản thực (xem bên dưới).
- [ ] **P1.6:** Quyết định tiếp tục / điều chỉnh dựa trên tiêu chí của Pilot.

## Mô phỏng có kiểm soát (P1.2)
Bộ sinh tạo $\Lambda_{\text{raw}}$ và nhãn vàng $y$ với các tham số điều khiển được:

| Tham số | Ý nghĩa | Giá trị mặc định |
| :--- | :--- | :---: |
| `n_samples` | Số mẫu $N$ | 10 000 |
| `n_lfs` | Số LF $M$ | 5 |
| `n_classes` | Số lớp $K$ | 64 |
| `zipf_a` | Độ lệch phân phối đuôi dài của $y$ | 1.1 |
| `rho` | Tương quan cặp giữa các LF trong cùng cụm | 0.5 đến 0.95 |
| `shortcut_prob` | Xác suất một mẫu chứa từ khóa bẫy | 0.1 đến 0.4 |
| `shortcut_lfs` | Số LF cùng bám vào từ khóa bẫy ($\lvert J_S \rvert$) | 2 đến 3 |

Với mẫu chứa từ khóa bẫy, các LF trong $J_S$ cùng bỏ phiếu cho nhãn gắn với từ khóa đó, **bất kể** nhãn thật. Mô phỏng đồng thời lưu nhãn vàng và cờ "mẫu có đồng thuận giả" để đo `false_agreement_rate` chính xác. Bộ sinh chỉ mô phỏng $\Lambda$; xác suất phản thực chỉ có ở Pilot (dữ liệu thật).

## Pilot 500 mẫu: kiểm chứng giả thuyết phản thực (P1.5)

!!! question "Giả thuyết"
    **H1:** phiếu sai (đặc biệt phiếu thuộc đồng thuận giả) có $\text{CausalScore}$ thấp hơn phiếu đúng, vì lời giải thích (span) của chúng không thực sự quyết định dự đoán. Nếu sai, cổng không có giá trị chẩn đoán và phải thiết kế lại trước khi làm tiếp.

**Quy trình**

1. Lấy 500 mẫu có nhãn vàng, phân tầng theo lớp, từ một tập đa lớp trong WRENCH (ví dụ ChemProt hoặc SemEval).
2. Chạy Stage 1 với hội đồng SLM cục bộ (3B–8B, nhiều prompt) để có $\Lambda_{\text{raw}}$, spans $C_{ij}$ và $P_{\text{SLM}}(\hat{y}_{ij}\mid x_i)$.
3. Với mỗi phiếu, tính $P_{\text{SLM}}(\hat{y}_{ij}\mid x_i^{\text{do}(C=\emptyset)})$ và $\Delta P$.
4. **Đối chứng ngẫu nhiên:** lặp lại bước 3 nhưng che một span ngẫu nhiên có cùng độ dài, để loại trừ khả năng xác suất sụt chỉ vì văn bản bị che nói chung.
5. Tính các chỉ số bên dưới và ghi vào MLflow (experiment `phase1-pilot`).

| Chỉ số Pilot | Ý nghĩa |
| :--- | :--- |
| AUROC của `CausalScore` | Khả năng phân biệt phiếu đúng và sai (kỳ vọng $> 0.5$) |
| $\overline{\Delta P}$ phiếu đúng vs sai | Độ sụt xác suất trung bình theo từng nhóm |
| $\Delta P$ span thật vs span ngẫu nhiên | Kiểm tra đối chứng: span thật phải sụt nhiều hơn |
| `false_agreement_rate` trước/sau cổng | Tỉ lệ mẫu có đồng thuận giả giảm bao nhiêu |
| Precision phiếu giữ lại vs bị loại | Cổng có loại đúng phiếu sai không |
| Coverage sau cổng | Chi phí của cổng (độ thưa tăng thêm) |

!!! warning "Tiêu chí quyết định (đề xuất, cần điều chỉnh)"
    Tiếp tục nếu: AUROC có khoảng tin cậy bootstrap 95% nằm trên 0.5; precision phiếu giữ lại cao hơn precision toàn bộ phiếu; và $\Delta P$ của span thật cao hơn span ngẫu nhiên. Các ngưỡng cụ thể chưa được chốt, 500 mẫu chỉ đủ để nhận biết hướng, không đủ để kết luận mạnh.

## Theo dõi thực nghiệm với MLflow
```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("phase1-simulation")   # hoặc "phase1-pilot"
```
Chỉ số ghi mỗi lần chạy: `macro_f1`, `rare_class_f1`, `ece`, `brier_score`, `condition_number_kappa`, `false_agreement_rate`, `runtime_sec`, `peak_ram_mb` (định nghĩa ở [Giai đoạn 3](phase3-optimizer.md#chi-so-mlflow)). Xem giao diện bằng `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Bảng kết quả Baseline (cập nhật sau khi chạy P1.3)

| Phương pháp | Macro-F1 | rare_class_f1 | ECE | false_agreement_rate | Thời gian chạy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Majority Vote | *Đang chờ* | *Đang chờ* | *Đang chờ* | *Đang chờ* | *Đang chờ* |
| Snorkel v0.9 `LabelModel` (mặc định) | *Đang chờ* | *Đang chờ* | *Đang chờ* | *Đang chờ* | *Đang chờ* |