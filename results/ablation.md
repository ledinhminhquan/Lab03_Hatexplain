# Ablation λ = 0: tác dụng của giám sát attention

Giám sát (`as_run`, λ = 100) so với không giám sát (λ = 0, `train_att` tắt), cùng mọi cấu hình khác của biến thể HateXplain. Δ = giám sát − không giám sát. `CI 95% của Δ`: `ghép cặp` là bootstrap ghép cặp theo bài test (1.000 lần lấy mẫu lại, seed 0): cùng một mẫu bài cho mọi bên; mỗi mẫu tính độ đo cho từng seed, lấy trung bình qua seed rồi lấy hiệu. `Welch qua seed` là khoảng Welch t của hiệu hai trung bình qua seed, cho độ đo không tính được theo từng bài (AUROC, IOU F1, GMB). Suff. ↓: thấp hơn là tốt hơn.

Bảng này không có kết luận §4.4: quy tắc đăng ký trước chỉ so proposed với as_run (bảng option2), và ở đó chỉ nhãn `cải thiện` được đăng ký, các nhãn khác chỉ để mô tả. Ở đây chỉ đọc Δ và CI của nó.

## BiRNN-HateXplain (`birnn_hatexplain`)

| Độ đo | Lớp | không giám sát (λ = 0) | as_run (λ = 100) | Δ | CI 95% của Δ | Loại CI |
|---|---|---|---|---|---|---|
| Acc | 3 | 0.631 ± 0.018 | 0.640 ± 0.010 | +0.009 | [-0.002, +0.021] | ghép cặp |
| Macro F1 | 3 | 0.617 ± 0.021 | 0.624 ± 0.009 | +0.007 | [-0.005, +0.019] | ghép cặp |
| AUROC | 3 | 0.797 ± 0.012 | 0.806 ± 0.008 | +0.010 | [-0.015, +0.034] | Welch qua seed |
| IOU F1 | 3 | 0.200 ± 0.004 | 0.227 ± 0.002 | +0.026 | [+0.018, +0.035] | Welch qua seed |
| Token F1 | 3 | 0.428 ± 0.004 | 0.504 ± 0.003 | +0.076 | [+0.068, +0.084] | ghép cặp |
| AUPRC | 3 | 0.723 ± 0.013 | 0.841 ± 0.005 | +0.118 | [+0.108, +0.128] | ghép cặp |
| Comp. | 3 | 0.294 ± 0.040 | 0.277 ± 0.079 | -0.017 | [-0.026, -0.007] | ghép cặp |
| Suff. ↓ | 3 | 0.035 ± 0.016 | 0.030 ± 0.026 | -0.005 | [-0.012, +0.003] | ghép cặp |
| Comp. (bỏ bài rỗng) | 3 | 0.282 ± 0.039 | 0.266 ± 0.079 | -0.016 | [-0.025, -0.006] | ghép cặp |
| Suff. ↓ (bỏ bài rỗng) | 3 | 0.037 ± 0.017 | 0.032 ± 0.027 | -0.005 | [-0.014, +0.002] | ghép cặp |
| GMB-Sub | 2 | 0.664 ± 0.019 | 0.712 ± 0.010 | +0.048 | [+0.008, +0.088] | Welch qua seed |
| GMB-BPSN | 2 | 0.523 ± 0.121 | 0.619 ± 0.018 | +0.096 | [-0.197, +0.389] | Welch qua seed |
| GMB-BNSP | 2 | 0.710 ± 0.018 | 0.706 ± 0.007 | -0.004 | [-0.044, +0.035] | Welch qua seed |
| Macro F1 Davidson | 3 | 0.363 ± 0.053 | 0.351 ± 0.019 | -0.012 | [-0.027, +0.003] | ghép cặp |
| Macro F1 Davidson (không rt/<url>) | 3 | 0.409 ± 0.045 | 0.382 ± 0.028 | -0.027 | [-0.046, -0.007] | ghép cặp |
| Macro F1 nhị phân Davidson | 2 | 0.438 ± 0.036 | 0.340 ± 0.017 | -0.099 | [-0.111, -0.086] | ghép cặp |

Cặp của Bảng 5 (`birnn_attn` so với `birnn_hatexplain`) khác nhau ở nhiều chỗ ngoài giám sát: `hidden_size` 128 so với 64; `drop_embed` 0.2 so với 0.5; `drop_hidden` 0.2 so với 0.1; `train_embed` False so với True. Vì vậy chỉ ablation này tách được tác dụng của giám sát.

## BERT-HateXplain (`bert_hatexplain`)

| Độ đo | Lớp | không giám sát (λ = 0) | as_run (λ = 100) | Δ | CI 95% của Δ | Loại CI |
|---|---|---|---|---|---|---|
| Acc | 3 | 0.692 ± 0.008 | 0.686 ± 0.001 | -0.006 | [-0.018, +0.006] | ghép cặp |
| Macro F1 | 3 | 0.684 ± 0.005 | 0.680 ± 0.002 | -0.004 | [-0.016, +0.008] | ghép cặp |
| AUROC | 3 | 0.851 ± 0.005 | 0.849 ± 0.002 | -0.002 | [-0.012, +0.008] | Welch qua seed |
| IOU F1 | 3 | 0.127 ± 0.005 | 0.142 ± 0.003 | +0.015 | [+0.004, +0.027] | Welch qua seed |
| Token F1 | 3 | 0.410 ± 0.016 | 0.561 ± 0.010 | +0.151 | [+0.142, +0.161] | ghép cặp |
| AUPRC | 3 | 0.604 ± 0.080 | 0.863 ± 0.011 | +0.259 | [+0.247, +0.270] | ghép cặp |
| Comp. | 3 | 0.436 ± 0.046 | 0.557 ± 0.041 | +0.121 | [+0.106, +0.136] | ghép cặp |
| Suff. ↓ | 3 | 0.184 ± 0.063 | 0.058 ± 0.017 | -0.125 | [-0.139, -0.111] | ghép cặp |
| Comp. (bỏ bài rỗng) | 3 | 0.435 ± 0.046 | 0.557 ± 0.041 | +0.122 | [+0.108, +0.138] | ghép cặp |
| Suff. ↓ (bỏ bài rỗng) | 3 | 0.184 ± 0.063 | 0.058 ± 0.017 | -0.126 | [-0.140, -0.111] | ghép cặp |
| GMB-Sub | 2 | 0.788 ± 0.011 | 0.797 ± 0.013 | +0.009 | [-0.018, +0.036] | Welch qua seed |
| GMB-BPSN | 2 | 0.743 ± 0.008 | 0.740 ± 0.026 | -0.003 | [-0.060, +0.055] | Welch qua seed |
| GMB-BNSP | 2 | 0.794 ± 0.011 | 0.797 ± 0.009 | +0.002 | [-0.021, +0.025] | Welch qua seed |
| Macro F1 Davidson | 3 | 0.470 ± 0.040 | 0.504 ± 0.008 | +0.035 | [+0.015, +0.052] | ghép cặp |
| Macro F1 Davidson (không rt/<url>) | 3 | 0.482 ± 0.036 | 0.493 ± 0.013 | +0.011 | [-0.013, +0.035] | ghép cặp |
| Macro F1 nhị phân Davidson | 2 | 0.493 ± 0.063 | 0.577 ± 0.048 | +0.084 | [+0.073, +0.096] | ghép cặp |

Cặp của Bảng 5 (`bert` so với `bert_hatexplain`) khác nhau ở nhiều chỗ ngoài giám sát: `learning_rate` 5e-05 so với 2e-05; `class_weights` 'none' so với 'train'. Vì vậy chỉ ablation này tách được tác dụng của giám sát.
