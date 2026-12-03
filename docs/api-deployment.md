# Đặc tả API & Tích hợp Production

## Giao diện chuẩn (Scikit-learn / Snorkel compatible)
Thư viện hoạt động theo cơ chế hộp đen (black-box) trên ma trận nhãn \(\Lambda\):

```python
from src.optimizer import AdaptiveLabelOptimizer

optimizer = AdaptiveLabelOptimizer(corr_threshold=0.85, min_overlap=0.05)
probs = optimizer.fit_predict_proba(L_train, L_val=L_val, y_val=y_val)
report = optimizer.get_diagnostics()
```

## Tiêu chí nghiệm thu Production
* Độc lập hoàn toàn với số lượng $M$ và cách viết LFs của người dùng.
* Giảm đáng kể ECE (cải thiện độ tin cậy của ngưỡng lọc tự động).
* Thời gian chạy trên CPU tương đương bản gốc.
