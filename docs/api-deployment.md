# Đặc tả API & Tích hợp Production

!!! note "Trạng thái"
    Các ví dụ dưới đây là **đặc tả giao diện** theo thiết kế ở [Giai đoạn 3](phase3-optimizer.md). `AdaptiveMO` là bí danh của `AdaptiveLabelOptimizer` (giữ tương thích API cũ).

## Giao diện chuẩn (Scikit-learn / Snorkel compatible)
Hai thành phần độc lập, ghép được với nhau:

| Thành phần | Module | Vai trò |
| :--- | :--- | :--- |
| `CausalScoreGate` | `src/causal_gate.py` | Stage 2: $\Lambda_{\text{raw}} \to \Lambda_{\text{causal}}$ (chỉ cần ở S2) |
| `AdaptiveMO` | `src/optimizer.py` | Stage 3: $\Lambda \to P$, hộp đen trên ma trận nhãn |

## Chế độ S1: chỉ chạy `AdaptiveMO` trên ma trận $\Lambda$
Dùng khi chỉ có ma trận nhãn (ví dụ từ WRENCH), không có spans.

```python
import time
import resource
import mlflow
from sklearn.metrics import f1_score

from src.optimizer import AdaptiveMO
from src.calibrator import expected_calibration_error

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("adaptive-causal-ws")

with mlflow.start_run(run_name="s1_adaptive_mo"):
    optimizer = AdaptiveMO(corr_threshold=0.85, min_overlap=0.05)

    start_time = time.time()
    probs = optimizer.fit_predict_proba(L_train, L_val=L_val, y_val=y_val)
    runtime_sec = time.time() - start_time
    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KB -> MB

    report = optimizer.get_diagnostics()
    predictions = probs.argmax(axis=1)   # đánh giá trên tập có nhãn vàng

    mlflow.log_metric("macro_f1", f1_score(y_train, predictions, average="macro"))
    mlflow.log_metric("ece", expected_calibration_error(probs, y_train))
    mlflow.log_metric("condition_number_kappa", report["kappa_global"])
    mlflow.log_metric("runtime_sec", runtime_sec)
    mlflow.log_metric("peak_ram_mb", peak_ram_mb)
```

## Chế độ S2: `CausalScoreGate` → `AdaptiveMO` kèm log MLflow
Dùng khi có văn bản gốc. Stage 1 (trong `experiments/`) đã sinh `L_raw`, `p_orig` (xác suất SLM trên văn bản gốc) và `p_do` (xác suất sau khi che span), cùng shape $(N, M)$.

```python
import time
import resource
import mlflow
from sklearn.metrics import f1_score

from src.causal_gate import CausalScoreGate
from src.optimizer import AdaptiveMO
from src.calibrator import expected_calibration_error

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("adaptive-causal-ws")

with mlflow.start_run(run_name="s2_causal_gate_adaptive_mo"):
    # Stage 2: cổng cứng. tau chỉ được học trên tập train, rồi dùng lại cho val.
    gate = CausalScoreGate(tau="quantile", quantile=0.25, on_missing_span="abstain")
    L_train_causal = gate.fit_transform(L_train_raw, p_orig=p_orig_train, p_do=p_do_train)
    L_val_causal = gate.transform(L_val_raw, p_orig=p_orig_val, p_do=p_do_val)

    # Stage 3: Adaptive MO (có thể dùng điểm CausalScore để chọn LF đại diện khi tỉa)
    optimizer = AdaptiveMO(corr_threshold=0.85, min_overlap=0.05)

    start_time = time.time()
    probs = optimizer.fit_predict_proba(
        L_train_causal,
        L_val=L_val_causal,
        y_val=y_val,
        causal_scores=gate.scores_,
    )
    runtime_sec = time.time() - start_time
    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    report = optimizer.get_diagnostics()
    gate_report = gate.report_
    predictions = probs.argmax(axis=1)

    mlflow.log_param("tau", gate_report["tau"])
    mlflow.log_metric("macro_f1", f1_score(y_train, predictions, average="macro"))
    mlflow.log_metric("ece", expected_calibration_error(probs, y_train))
    mlflow.log_metric("condition_number_kappa", report["kappa_global"])
    mlflow.log_metric("false_agreement_rate", false_agreement_rate(L_train_causal, y_train))
    mlflow.log_metric("runtime_sec", runtime_sec)
    mlflow.log_metric("peak_ram_mb", peak_ram_mb)
```

!!! info "Ghi chú về ví dụ"
    * `false_agreement_rate` và `rare_class_f1` là hàm tiện ích của `experiments/` (định nghĩa ở [Giai đoạn 3](phase3-optimizer.md#chi-so-mlflow)); hàm `rare_class_f1` ghi tương tự `macro_f1` nhưng chỉ trên các lớp đuôi.
    * `runtime_sec` chỉ đo khâu gộp nhãn. Chi phí suy luận SLM ở Stage 1 và tính `p_do` được báo cáo riêng.
    * Ở S2, `gate.transform` phải được dùng cho cả val và dữ liệu mới, với cùng $\tau$ đã học.

## Dự đoán trên batch mới
```python
L_new_causal = gate.transform(L_new_raw, p_orig=p_orig_new, p_do=p_do_new)   # chỉ ở S2
probs_new = optimizer.predict_proba(L_new_causal)
mask = optimizer.get_diagnostics()["zero_evidence_mask_last"]   # hàng không có bằng chứng
```
Ở S1, bỏ dòng đầu và dùng thẳng `optimizer.predict_proba(L_new)`.

## Tiêu chí nghiệm thu Production
* **Chất lượng:** Macro-F1 ngang hoặc hơn Majority Vote và `LabelModel` mặc định trên các tập thưa, nhiều lớp.
* **Hiệu chỉnh:** giảm ECE ít nhất $40\%$ so với `LabelModel` chưa hiệu chỉnh trên các benchmark có LF tương quan.
* **Chi phí:** thời gian và bộ nhớ của khâu gộp nhãn trong phạm vi $1.5\times$ Snorkel chuẩn.
* **Bất biến miền:** chạy end-to-end trên mọi dataset với cùng siêu tham số, không chỉnh luật thủ công, và độc lập với số LF $M$ và cách viết LF.