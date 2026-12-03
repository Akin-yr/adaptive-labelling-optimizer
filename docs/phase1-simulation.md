# Giai đoạn 1: Mô phỏng bài toán hiện tại

!!! abstract "Mục tiêu"
    Dựng môi trường thực nghiệm khép kín trên ma trận giả lập có kiểm soát để tái hiện hành vi của `Snorkel LabelModel` hiện tại mà không phụ thuộc dữ liệu bảo mật.

## Danh sách đầu việc
- [x] **P1.1:** Khởi tạo cấu trúc repo GitHub & hệ thống tài liệu chia tab (`mkdocs`).
- [ ] **P1.2:** Viết bộ sinh dữ liệu giả lập `L_matrix` ($N=10.000, M=5, K=64$) mô phỏng phân phối đuôi dài và LFs trùng lặp.
- [ ] **P1.3:** Chạy baseline với `Snorkel LabelModel` và `MajorityLabelVoter`.
- [ ] **P1.4:** Ghi nhận bộ chỉ số chuẩn: `Macro-F1`, `Coverage`, `ECE / Brier Score`, `Runtime`.

## Bảng kết quả Baseline (Cập nhật sau khi chạy P1.3)

| Phương pháp | Macro-F1 | Coverage | ECE (Độ lệch xác suất) | Thời gian chạy |
| :--- | :---: | :---: | :---: | :---: |
| Majority Vote | *Đang chờ* | *Đang chờ* | *Đang chờ* | *Đang chờ* |
| Snorkel LabelModel (Mặc định) | *Đang chờ* | *Đang chờ* | *Đang chờ* | *Đang chờ* |
