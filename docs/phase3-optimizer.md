# Giai đoạn 3: Thiết kế Adaptive Causal-WS & Kiến trúc Modules

!!! abstract "Phạm vi"
    Tài liệu đặc tả 5 module trong `src/` (Stage 2 và Stage 3), kế hoạch benchmark WRENCH và Ablation 2×2. Stage 1 (Multi-SLM LFs) nằm ngoài `src/`, trong `experiments/`.

## 1. Tổng quan và quy ước

| Module | Stage | Nhiệm vụ |
| :--- | :---: | :--- |
| `src/causal_gate.py` *(mới)* | 2 | Cổng cứng `CausalScore`: $\Lambda_{\text{raw}} \to \Lambda_{\text{causal}}$ |
| `src/profiler.py` | 3 | Chẩn đoán cấu trúc ma trận: sparsity, overlap, NMI, $\kappa(O)$ |
| `src/router.py` | 3 | Tỉa LF tương quan, chia lớp head/tail, gộp nhãn, fallback |
| `src/calibrator.py` | 3 | Temperature Scaling tối ưu ECE |
| `src/optimizer.py` | 3 | API thống nhất `fit` / `predict_proba` / `get_diagnostics` |

**Ký hiệu.** $N$ mẫu, $M$ LF (tương ứng $m$ trong proposal), $K$ lớp; $\Lambda \in \{-1, \dots, K-1\}^{N \times M}$ với $-1$ là `ABSTAIN`. Ma trận chỉ báo one-hot $\Psi \in \{0,1\}^{N \times (M \cdot K)}$, $\psi_{j,k} = \mathbb{1}[\Lambda_{\cdot j} = k]$.

```mermaid
flowchart LR
    A["L_raw (N×M)<br/>+ P_orig, P_do, spans"] --> G["CausalScoreGate"]
    B["L_raw từ WRENCH (S1)"] -.->|"bỏ qua gate"| P
    G --> P["MatrixProfiler"]
    P --> R["HybridRouter<br/>(LabelModel cho head)"]
    R --> C["Calibrator"]
    C --> O["AdaptiveLabelOptimizer<br/>trả P (N×K)"]
```

---

## 2. `src/causal_gate.py`: Hard CausalScore Gate (Stage 2)

**Công thức.** Với phiếu $\hat{y}_{ij} = \Lambda_{\text{raw}, ij} \neq -1$ và span $C_{ij}$:

$$
\Delta P_{ij} = P_{\text{SLM}}(\hat{y}_{ij} \mid x_i) - P_{\text{SLM}}\big(\hat{y}_{ij} \mid x_i^{\text{do}(C_{ij}=\emptyset)}\big),
\qquad
\text{CS}_{ij} = P_{\text{SLM}}(\hat{y}_{ij} \mid x_i) \cdot \Delta P_{ij}
$$

$$
\Lambda_{\text{causal}, ij} =
\begin{cases}
\Lambda_{\text{raw}, ij} & \text{nếu } \text{CS}_{ij} \ge \tau \\
-1 & \text{ngược lại}
\end{cases}
$$

Can thiệp là **tối thiểu**: chỉ che đúng span $C_{ij}$ bằng token trung tính, giữ nguyên cú pháp, để tránh trôi ngữ nghĩa (đổi nhãn) do viết lại văn bản.

| Vào / ra | Shape | Ghi chú |
| :--- | :---: | :--- |
| `L_raw` | $(N, M)$ int | $-1$ = abstain |
| `p_orig` | $(N, M)$ float | $P_{\text{SLM}}(\hat{y}\mid x)$; bỏ qua ở ô abstain |
| `p_do` | $(N, M)$ float | $P_{\text{SLM}}(\hat{y}\mid x^{\text{do}})$, tính ở Stage 1/helper |
| `L_causal` | $(N, M)$ int | Chỉ có thể thêm abstain, không bao giờ đổi nhãn |
| `scores_` | $(N, M)$ float | $\text{CS}$; `NaN` ở ô abstain |
| `report_` | dict | `tau`, số phiếu trước/sau, tỉ lệ loại theo từng LF, coverage trước/sau |

**Chọn $\tau$ không cần nhãn vàng.** `tau` có thể là số thực, hoặc `"quantile"` (loại $q$ phần trăm thấp nhất của phân phối $\text{CS}$ trên tập train, mặc định $q = 0.25$). $q$ là siêu tham số cần ablation, giá trị mặc định chỉ là điểm khởi đầu. $\tau$ được **lưu lại** sau `fit_transform` và dùng lại cho val/test/batch mới.

!!! warning "Các trường hợp biên"
    * **Ô abstain:** giữ nguyên $-1$, điểm `NaN`.
    * **$\Delta P < 0$** (che span làm mô hình *tự tin hơn*): $\text{CS} < 0$, phiếu bị loại; đây là dấu hiệu mạnh của tín hiệu bẫy.
    * **Span rỗng, không tìm thấy trong văn bản, hoặc che quá nhiều** (`max_span_ratio`, mặc định 0.5 độ dài): theo `on_missing_span` (mặc định `"abstain"`, lựa chọn an toàn; `"keep"` để giữ phiếu).
    * **Gate quá chặt:** nếu coverage sau gate thấp hơn `min_coverage`, chỉ **cảnh báo** (không tự hạ $\tau$), vì việc này làm lệch thí nghiệm.
    * **S1 (không có spans):** không gọi gate; $\Lambda_{\text{causal}} = \Lambda_{\text{raw}}$.
    * **Xác suất SLM với $K$ lớn:** $P_{\text{SLM}}(\hat{y}\mid x)$ lấy từ log-prob của các nhãn ứng viên chuẩn hóa softmax (hoặc top-$k$ ứng viên cộng nhóm "khác" khi $K = 64$).

**Luồng xử lý:** (1) kiểm tra shape và span hợp lệ, (2) tính $\Delta P$ và $\text{CS}$ cho từng phiếu, (3) xác định $\tau$ (chỉ lần `fit`), (4) đưa phiếu dưới ngưỡng về $-1$, (5) tạo `report_`.

---

## 3. `src/profiler.py`: MatrixProfiler

Chẩn đoán hoàn toàn trên $\Lambda_{\text{causal}}$, không biết nội dung LF.

* **Thống kê LF:** $\text{coverage}_j$, $\text{overlap}_j$, $\text{conflict}_j$ theo định nghĩa Snorkel; mật độ nhãn $d_\Lambda = \frac{1}{N}\sum_{i,j}\mathbb{1}[\Lambda_{ij} \neq -1]$; độ thưa $s = 1 - d_\Lambda / M$.
* **Hỗ trợ lớp:** $n_k = \lvert\{(i,j) : \Lambda_{ij} = k\}\rvert$ và số LF thực sự bỏ phiếu cho lớp $k$.
* **NMI cặp**, tính trên các hàng cả hai LF cùng bỏ phiếu:

$$
\text{NMI}(j,l) = \frac{2\, I(\Lambda_{\cdot j}; \Lambda_{\cdot l})}{H(\Lambda_{\cdot j}) + H(\Lambda_{\cdot l})}
$$

* **Số điều kiện.** $O = \frac{1}{N}\Psi^\top \Psi + \epsilon I$ và $\kappa(O) = \lambda_{\max}(O) / \lambda_{\min}(O)$ (qua `eigvalsh`). Với lớp $k$ ta dùng khối $O_{\mathcal{S}(k)}$ gồm các cột $\psi_{j,k'}$ với $k' \in \mathcal{S}(k)$ của những LF **có bỏ phiếu cho lớp đó ít nhất một lần**.

| Đầu ra (`profile` dict) | Shape |
| :--- | :---: |
| `coverage`, `overlap`, `conflict` | $(M,)$ |
| `nmi` | $(M, M)$, đối xứng, đường chéo 1 |
| `class_support` $n_k$, `class_voters` | $(K,)$ |
| `kappa_global` | scalar |
| `kappa_by_class` | $(K,)$, `inf` nếu lớp có ít hơn 2 LF hoạt động |
| `density`, `sparsity` | scalar |

**Cụm lớp $\mathcal{S}(k)$.** Mặc định `class_clusters="singleton"` ($\mathcal{S}(k) = \{k\}$): rẻ và dễ diễn giải. Tùy chọn `"confusion"` gộp các lớp hay bị các LF bỏ phiếu mâu thuẫn thành thành phần liên thông; đây là hướng mở rộng, chưa phải mặc định.

!!! warning "Các trường hợp biên"
    * Hai LF đồng bỏ phiếu ở ít hơn `min_overlap` $\cdot N$ hàng: NMI không đủ tin cậy, đặt `NaN` và **không** dùng để tỉa.
    * Ma trận toàn abstain, hoặc một LF không bao giờ bỏ phiếu: coverage bằng 0, loại LF khỏi $O$ để tránh cột 0; phát cảnh báo.
    * $K = 64$, $M = 5$ cho $d_O = 320$: `eigvalsh` rẻ; với $K$ lớn hơn nhiều, chỉ tính khối theo lớp.
    * Ridge $\epsilon$ (mặc định $10^{-6}$) tránh chia cho 0 nhưng **không** làm $\kappa$ nhỏ đi một cách giả tạo: dùng cùng $\epsilon$ ở mọi lần so sánh.

---

## 4. `src/router.py`: HybridRouter

**Backbone Matrix Completion không được viết lại:** `router.py` import trực tiếp `LabelModel` của Snorkel và dùng nó cho các lớp ổn định $\mathcal{Y}_{\text{head}}$.

```python
from snorkel.labeling.model import LabelModel
```

### 4.1 Tỉa tương quan có ràng buộc an toàn
1. Gom LF thành cụm liên thông theo $\text{NMI}(j,l) > \theta_{\text{nmi}}$ (tham số `corr_threshold`).
2. Mỗi cụm giữ **một đại diện**: LF có $\text{CS}$ trung bình cao nhất (nếu có `causal_scores`), nếu không thì coverage cao nhất.
3. Xử lý cụm lớn trước. Một lần tỉa bị **hoàn tác** nếu làm (a) coverage hàng (tỉ lệ mẫu có ít nhất một phiếu) thấp hơn $\rho$ lần mức trước tỉa, hoặc (b) một lớp còn ít hơn $\min(m_{\min}, \text{số voter ban đầu})$ LF bỏ phiếu.

### 4.2 Chia lớp head và tail
Sau khi tỉa, tính lại hồ sơ rồi chia:

$$
\mathcal{Y}_{\text{head}} = \{k : n_k \ge n_{\min},\ \ \text{voters}(k) \ge m_{\min},\ \ \kappa(O_{\mathcal{S}(k)}) \le \kappa_{\max}\},
\qquad
\mathcal{Y}_{\text{tail}} = \mathcal{Y} \setminus \mathcal{Y}_{\text{head}}
$$

Điều kiện $m_{\min} = 3$ phản ánh yêu cầu định danh: dưới 3 LF độc lập có điều kiện thì độ chính xác của lớp đó không ước lượng được từ đồng thuận.

### 4.3 Head: `LabelModel` (Matrix Completion)
* Nén nhãn head về chỉ số liên tiếp $0..\lvert\mathcal{Y}_{\text{head}}\rvert - 1$, phiếu cho lớp tail được coi là abstain, rồi `LabelModel(cardinality=|Y_head|).fit(...)`, cuối cùng ánh xạ ngược về $K$ lớp.
* Nếu $\lvert\mathcal{Y}_{\text{head}}\rvert < 2$ thì bỏ qua nhánh head (toàn bộ vào tail).
* **Shrinkage** $\hat{\Sigma}_\gamma = (1-\gamma)\hat{\Sigma} + \gamma\,\text{diag}(\hat{\Sigma})$ là mục tiêu thiết kế, nhưng `LabelModel` của Snorkel không cho can thiệp vào hiệp phương sai.

!!! warning "Quyết định thiết kế còn mở: shrinkage"
    Vì không được viết lại Matrix Completion, bản đầu tiên xấp xỉ shrinkage bằng tham số điều hòa `l2` của `LabelModel.fit` (`l2` $\leftarrow \gamma$-tương đương). Shrinkage hiệp phương sai đúng nghĩa cần kế thừa/sửa `LabelModel`; việc này ngoài phạm vi hiện tại và nên được ghi nhận như một giới hạn khi báo cáo kết quả.

### 4.4 Tail: weighted vote one-coin
$$
P(y \mid \Lambda_{i\cdot}) \propto \pi_y \exp\Big(\sum_{j : \Lambda_{ij} \neq -1} w_j\, \mathbb{1}[\Lambda_{ij} = y]\Big),
\qquad w_j = \ln\frac{\alpha_j (K-1)}{1 - \alpha_j}
$$

* $\alpha_j$ (độ tin cậy của LF $j$): nếu có `y_val`, lấy precision trên val (làm mượt Laplace); nếu không, ước lượng bằng mức đồng thuận với đa số có trọng số của các LF còn lại (leave-one-out). Luôn kẹp trong $[1/K + \varepsilon,\ 1 - \varepsilon]$ để $w_j > 0$.
* $\pi$: tiên nghiệm lớp, ước lượng từ các hàng có phiếu (mặc định đều nếu không đủ dữ liệu).
* Không cần nghịch đảo ma trận.

### 4.5 Gộp head và tail
Với hàng $i$ gọi $a_i$ và $b_i$ là số phiếu rơi vào head và tail. Nhãn mềm là hỗn hợp $p_i = \frac{a_i}{a_i + b_i}\, p_i^{\text{head}} + \frac{b_i}{a_i + b_i}\, p_i^{\text{tail}}$ (mỗi thành phần đã nhúng về $K$ lớp). Đây là quy tắc đơn giản được chọn làm mặc định, cần so sánh trong ablation.

### 4.6 All-Abstain Fallback
Hàng không còn phiếu nào (do cổng hoặc do tỉa) nhận tiên nghiệm lớp $\hat{\pi}$ (ước lượng từ các hàng có phiếu, làm mượt về phân phối đều), và được đánh dấu trong `zero_evidence_mask`. Mặt nạ này cho phép tầng sau giảm trọng số các hàng đó, và để Calibrator không biến đổi chúng.

| Vào / ra | Shape |
| :--- | :---: |
| `L` (đã qua gate) | $(N, M)$ |
| `causal_scores` (tùy chọn) | $(N, M)$ |
| `probs` | $(N, K)$, hàng cộng bằng 1 |
| `zero_evidence_mask` | $(N,)$ bool |
| `kept_lfs`, `head_classes`, `tail_classes` | danh sách chỉ số |

!!! warning "Các trường hợp biên"
    * Tất cả LF cùng một cụm NMI: giữ một LF, cảnh báo rằng hệ chỉ còn một nguồn.
    * Lớp không LF nào bỏ phiếu: nằm ở tail với $\alpha$ không xác định, chỉ nhận xác suất từ $\pi$.
    * `LabelModel.fit` có thể lỗi khi quá ít LF hoặc quá ít phiếu (không đủ điều kiện định danh): bắt ngoại lệ, chuyển toàn bộ sang tail, ghi lý do vào diagnostics.

---

## 5. `src/calibrator.py`: Temperature Scaling

$$
\tilde{y}_i = \text{softmax}\big(z_i / T\big), \quad z_i = \log\big(\max(p_i, \varepsilon)\big), \quad
T^\star = \arg\min_{T > 0}\ \text{ECE}\big(\text{softmax}(z / T);\ \mathcal{V}\big)
$$

$$
\text{ECE} = \sum_{b=1}^{B} \frac{\lvert \mathcal{B}_b \rvert}{\lvert \mathcal{V} \rvert}\ \big\lvert\, \text{acc}(\mathcal{B}_b) - \text{conf}(\mathcal{B}_b)\,\big\rvert
$$

* ECE không khả vi, nên $T$ được tìm bằng **lưới log** (mặc định $T \in [0.25, 5]$, 60 điểm, $B = 10$ bin), lấy NLL để phá thế hòa.
* Vào: `probs` $(N_{\text{val}}, K)$ và `y_val` $(N_{\text{val}},)$. Ra: $T^\star$, hàm `transform(probs)`, và hàm tiện ích `expected_calibration_error(probs, y)`.
* **Biên:** không có `y_val` thì $T = 1$ kèm cảnh báo; hàng `zero_evidence_mask` bị loại khỏi lúc khớp $T$ và **không** bị biến đổi; $\lvert\mathcal{V}\rvert$ nhỏ làm ECE ồn nên chỉ dùng **một** tham số vô hướng.

---

## 6. `src/optimizer.py`: AdaptiveLabelOptimizer

Điều phối Stage 3 và giữ tương thích API cũ (`corr_threshold`, `min_overlap`). Có bí danh `AdaptiveMO = AdaptiveLabelOptimizer`.

| Tham số | Ý nghĩa | Mặc định |
| :--- | :--- | :---: |
| `corr_threshold` | $\theta_{\text{nmi}}$ | 0.85 |
| `min_overlap` | Tỉ lệ hàng đồng bỏ phiếu tối thiểu để dùng NMI | 0.05 |
| `kappa_max` | Ngưỡng $\kappa$ cho head | cần hiệu chỉnh |
| `n_min` | Số phiếu tối thiểu của lớp head | cần hiệu chỉnh |
| `m_min` | Số LF tối thiểu mỗi lớp | 3 |
| `coverage_floor` | $\rho$ | cần hiệu chỉnh |
| `gamma` | Hệ số shrinkage (xấp xỉ, xem mục 4.3) | cần hiệu chỉnh |

!!! note "Hiệu chỉnh siêu tham số"
    Các giá trị "cần hiệu chỉnh" được chọn trên dữ liệu mô phỏng (Giai đoạn 1) và **cố định** cho mọi dataset WRENCH, để giữ tiêu chí bất biến miền.

| Phương thức | Vào | Ra |
| :--- | :--- | :--- |
| `fit(L_train, L_val=None, y_val=None, causal_scores=None)` | $(N,M)$, $(N_v,M)$, $(N_v,)$ | `self` |
| `predict_proba(L_new)` | $(N', M)$ | $(N', K)$ |
| `fit_predict_proba(...)` | như `fit` | $(N, K)$ |
| `get_diagnostics()` | | dict: `kappa_global`, `kappa_by_class`, `head_classes`, `tail_classes`, `pruned_lfs`, `temperature`, `zero_evidence_rate`, `zero_evidence_mask_last` |

**Luồng:** profile → tỉa và chia lớp → fit head/tail → gộp → fallback → khớp $T$ trên val → trả xác suất. `predict_proba` áp dụng lại đúng các LF đã giữ, mô hình head, $\alpha_j$ và $T^\star$ đã học.

---

## 7. Kế hoạch benchmark WRENCH

WRENCH được dùng làm **môi trường đánh giá chuẩn hóa**: có sẵn giao diện chung và cài đặt các label model kinh điển để so sánh công bằng.

| | Setting S1 | Setting S2 |
| :--- | :--- | :--- |
| **Đầu vào** | Ma trận LF có sẵn của WRENCH | Văn bản gốc, gán nhãn lại bằng hội đồng SLM |
| **Datasets** | SemEval, ChemProt, TREC, Yelp, IMDb | Cùng văn bản của các dataset đó (ưu tiên các tập đa lớp) |
| **Stage chạy** | Chỉ Stage 3 | Stage 1, 2 và 3 |
| **Kiểm chứng** | `HybridRouter`, `Calibrator` | `CausalScore` Gate và Adaptive MO |

!!! note "Về Yelp và IMDb"
    Hai tập này có ít lớp nên không đại diện cho chế độ $K$ lớn và đuôi dài; đóng vai trò đối chứng "chế độ dễ" để chắc chắn Adaptive MO không làm tệ đi trường hợp bình thường.

Chi phí Stage 1 và 2 (suy luận SLM, hai lần mỗi phiếu) được báo cáo **riêng**; tiêu chí chi phí $\le 1.5\times$ chỉ áp dụng cho khâu gộp nhãn so với Snorkel chuẩn.

## 8. Ablation Study 2×2

| Cấu hình | Gộp nhãn | Cổng `CausalScore` | Chạy ở |
| :--- | :--- | :---: | :---: |
| Baseline | Snorkel v0.9 (Matrix Completion, độc lập có điều kiện) | Không | S1, S2 |
| A | Heuristic MO 2017 | Không | S1, S2 |
| B | Heuristic MO 2017 | Có | S2 |
| C | Adaptive MO | Không | S1, S2 |
| D | **Adaptive MO** | **Có** | S2 |

* Ở **S1** không có spans nên cột "Có cổng" không tồn tại; S1 chỉ cho Baseline, A, C. Ma trận 2×2 đầy đủ chạy ở **S2**.
* Đối chứng bổ sung ở S2: (e) đảo thứ tự (Adaptive MO trước, cổng sau); (d) `CausalScore` làm một LF mềm thay vì cổng cứng; so với baseline lọc ngưỡng độ tin cậy thô.

!!! warning "Giả định về Heuristic MO 2017"
    Mô hình sinh gốc của Snorkel 2017 dựa trên lấy mẫu Gibbs. Bản tái hiện trong `experiments/mo_2017_baseline.py` chỉ giữ **logic quyết định** (chặn trên *modeling advantage* so với dung sai $\gamma$ để chọn giữa Majority Vote và mô hình sinh; chọn cặp tương quan bằng pseudolikelihood phạt $\ell_1$ với ngưỡng điểm khuỷu) và chạy trên backbone `LabelModel`. Đây là một xấp xỉ, cần ghi rõ khi báo cáo.

## 9. Chỉ số MLflow {#chi-so-mlflow}

Tracking URI: `sqlite:///mlflow.db`. Mỗi lần chạy ghi:

| Chỉ số | Định nghĩa |
| :--- | :--- |
| `macro_f1` | Macro-F1 của argmax nhãn mềm so với nhãn vàng |
| `rare_class_f1` | Macro-F1 chỉ trên các lớp đuôi (support thấp nhất, mặc định phân vị 25% theo nhãn vàng) |
| `ece` | ECE trên nhãn mềm, 10 bin |
| `brier_score` | $\frac{1}{n}\sum_i \lVert \tilde{y}_i - e_{y_i} \rVert^2$ |
| `condition_number_kappa` | $\kappa(O)$ toàn cục của ma trận đưa vào gộp nhãn |
| `false_agreement_rate` | Tỉ lệ mẫu mà $\ge 2$ LF bỏ phiếu và mọi phiếu cùng một nhãn **sai**, tính trên ma trận đưa vào gộp nhãn (nên ghi cả giá trị trước và sau cổng) |
| `runtime_sec` | Thời gian khâu gộp nhãn (không tính suy luận SLM) |
| `peak_ram_mb` | RAM đỉnh của tiến trình trong khâu gộp nhãn |