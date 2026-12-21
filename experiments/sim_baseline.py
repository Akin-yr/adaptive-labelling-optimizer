import json
import os
import time
import tracemalloc
import numpy as np
import mlflow

from sklearn.metrics import f1_score
from snorkel.labeling.model import LabelModel, MajorityLabelVoter

BENCHMARK_DATASETS = [
    "sms",       # Văn bản ngắn, nhiễu (2 lớp, 73 LFs)
    "youtube",   # Bình luận ngắn (2 lớp, 10 LFs)
    "trec",      # Phân loại câu hỏi ngắn (6 lớp, 68 LFs)
    "semeval",   # Nhiều lớp, ma trận cực thưa (9 lớp, 164 LFs)
    "chemprot",  # Nhiều lớp, trích xuất quan hệ (10 lớp, 26 LFs)
    "agnews",    # Phân loại chủ đề, nhiều LFs trùng lặp (4 lớp, 9 LFs)
]

# def download_wrench_dataset (dataset_name='trec', save_dir='data'):
#     base_url = f"https://githubusercontent.com{dataset_name}"
#     target_dir = os.path.join(save_dir, dataset_name)

#     if not os.path.exists(target_dir):
#         os.makedirs(target_dir)

#     file_names = ['label.json', 'train.json', 'test.json']
#     for fn in file_names:
#         local_file_path = os.path.join(target_dir, fn)
#         if not os.path.exists(local_file_path):
#             remote_url = f"{base_url}/{fn}"
#             urllib.request.urlretrieve(remote_url, local_file_path)

#     return target_dir

def load_wrench_split(dataset_dir, split='train'):
    file_path=os.path.join(dataset_dir, f"{split}.json")
 
    with open (file_path, "r", encoding='utf-8') as f:
        raw_data=json.load(f)

    L_list=[]
    y_list=[]

    for sample_id in raw_data:
        sample = raw_data[sample_id]
        L_list.append(sample['weak_labels'])
        y_list.append(sample['label'])

    L_matrix = np.array(L_list, dtype=int)
    y_vector = np.array(y_list, dtype = int)

    return L_matrix, y_vector

def compute_brier_and_ece(probs, y_true, n_bins=10):
    n_samples, n_classes= probs.shape
    total_brier=0.0

    for i in range(n_samples):
        true_class=y_true[i]
        for c in range (n_classes):
            target_val=1.0 if c == true_class else 0.0
            diff = probs[i, c] - target_val
            total_brier +=diff*diff

    brier_score=total_brier/n_samples 

    confidence=np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    ece_score = 0.0
    bin_boundaries = np.linspace(0.0, 1.0, n_bins+1)

    for b in range (n_bins):
        low, high = bin_boundaries[b], bin_boundaries[b+1]
        in_bin = []
        for i in range(n_samples):
            if (b == 0 and low <= confidence[i] <= high) or (b > 0 and low < confidence[i] <= high):
                in_bin.append(i)
        if len(in_bin) >0:
            avg_acc=sum(1.0 for idx in in_bin if predictions[idx] == y_true[idx])/len(in_bin)
            avg_confidence = sum(confidence[idx] for idx in in_bin)/len(in_bin)
            ece_score += abs(avg_acc-avg_confidence) * (len(in_bin) / n_samples)

    return float(brier_score), float(ece_score)

def benchmark_model(model_name, model, L_train, y_train,  L_eval, y_eval):
    tracemalloc.start()
    start_time=time.perf_counter()

    if hasattr(model, "fit"):
        model.fit(L_train, n_epochs=100, lr=0.01, seed=42)

    probs = model.predict_proba(L_eval)

    elapsed_time= time.perf_counter() - start_time
    _, peak_RAM_bytes= tracemalloc.get_traced_memory()
    tracemalloc.stop()

    active_indices = [i for i in range (L_eval.shape[0]) if np.any(L_eval[i] !=-1)]
    coverage = len(active_indices)/L_eval.shape[0]

    probs_active = probs[active_indices]
    y_eval_active = y_eval[active_indices]
    y_pred_active = np.argmax(probs_active, axis=1)

    macro_f1 = f1_score(y_eval_active, y_pred_active, average="macro", zero_division=0)

    n_classes = probs.shape[1]
    if n_classes == 2:
        rare_classes = np.array([1])
    else:
        train_classes, train_counts = np.unique(y_train, return_counts=True)
        rare_classes = train_classes[(train_counts.max() / train_counts >= 5.0) & (train_counts < 100)]

    per_class_f1 = f1_score(y_eval_active, y_pred_active, labels=np.arange(n_classes), average=None, zero_division=0)
    rare_f1 = round(float(np.mean(per_class_f1[rare_classes])), 4) if len(rare_classes) > 0 else None

    brier, ece = compute_brier_and_ece(probs_active, y_eval_active)

    return {
        "Method": model_name,
        "Macro-F1": round(float(macro_f1), 4),
        "Coverage": round(float(coverage), 4),
        "ECE": round(float(ece), 4),
        "Brier": round(float(brier), 4),
        "Time (s)": round(float(elapsed_time), 4),
        "Rare-F1": rare_f1,
        "Peak RAM (MB)": round(peak_RAM_bytes / (1024.0 * 1024.0), 2),
    }

def run_all_baselines():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Exp1_WRENCH_Baselines")

    for ds_name in BENCHMARK_DATASETS:
        ds_dir = os.path.join("data/classification", ds_name)
        L_train, y_train = load_wrench_split(ds_dir, "train")
        L_test, y_test = load_wrench_split(ds_dir, "test")

        with open(os.path.join(ds_dir, "label.json"), "r", encoding="utf-8") as f:
            n_classes = len(json.load(f))

        print(f"-DATASET: {ds_name.upper()} (N_test={L_test.shape[0]}, M_lfs={L_test.shape[1]}, K={n_classes})-")
        for name, clf in [
            ("MajorityVote", MajorityLabelVoter(cardinality=n_classes)),
            ("Snorkel LabelModel (No MO)", LabelModel(cardinality=n_classes, verbose=False)),
        ]:
            with mlflow.start_run(run_name=f"{ds_name}_{name}"):
                res = benchmark_model(name, clf, L_train, y_train, L_test, y_test)
                mlflow.log_params({"dataset": ds_name, "method": name, "n_classes": n_classes, "n_lfs": L_test.shape[1]})
                mlflow.log_metrics({k.lower().replace(" ", "_").replace("(", "").replace(")", ""): v for k, v in res.items() if k != "Method" and v is not None})
                print(res)

if __name__ == "__main__":
    run_all_baselines()