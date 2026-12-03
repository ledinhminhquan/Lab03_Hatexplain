# Kết quả tái lập HateXplain — Table 5 (AAAI 2021) = Table 6 (arXiv v2)

Mỗi biến thể ở mỗi λ một dòng `mean ± std` qua các seed (std mẫu, ddof=1). Hiệu năng và ERASER lấy từ các lượt 3 lớp, GMB từ các lượt 2 lớp; cột seed ghi số lượt 3 lớp/2 lớp, và ô nào lấy trung bình trên số seed khác số đó thì ghi thêm `(n=k)`. Dưới dòng là số của bài báo (Table 5 của bản AAAI 2021 mà repo trích, cũng là Table 6 của arXiv v2: hai bản cùng số liệu; chỉ dưới cấu hình của bài báo: λ = 100 với các mô hình HateXplain) và số notebook của repo gốc (`–` = notebook không báo cáo; notebook chạy BERT-HateXplain với λ = 0.001 nên số của nó đứng dưới dòng λ = 0.001).

Cột `§8 hiệu năng` (spec §8): `đạt` khi |Δ| ≤ 0.02 cho cả macro-F1 lẫn AUROC, với Δ = trung bình làm tròn 3 chữ số như bài báo trừ số của bài báo (cột Δ F1, Δ AUROC). Chỉ xét trung bình 3 seed của các dòng BiRNN, BiRNN-Attn, BiRNN-HateXplain (λ = 100), BERT và BERT-HateXplain (λ = 100); `– (n=k)` = chưa đủ 3 seed. R0 là một checkpoint: chỉ ghi Δ. Dòng λ = 0.001 chỉ so với notebook.

Nguồn số notebook (repo gốc, commit 01d7422; ô đếm từ 0): cột GMB của mọi mô hình lấy từ `third_party/HateXplain/Bias_Calculation_NB.ipynb` ô 24; các cột khác chỉ có cho BiRNN-HateXplain, lấy từ `Example_HateExplain.ipynb` của repo gốc (không chép vào repo này) ô 14 (macro-F1, AUROC) và ô 56 (năm độ đo ERASER). Dòng notebook của BiRNN-HateXplain vì thế ghép hai lần chạy notebook khác nhau: GMB của chính lần chạy Example_HateExplain (ô 36) là 0.664 / 0.656 / 0.704.

Các số này không tương đương trực tiếp: bài báo, notebook của repo gốc và các lượt ở đây không theo cùng một giao thức. Mã gốc tính trọng số lớp từ nhãn test, ở đây từ nhãn train; vocab GloVe của các mô hình BiRNN ở đây ít hơn của mã gốc 98 từ; notebook huấn luyện BiRNN-HateXplain với GloVe 42B (ở đây GloVe 840B) và chạy BERT-HateXplain với λ = 0.001 (bài báo: λ = 100).

Phạm vi: kế hoạch chỉ giải thích bằng attention ([Attn]) và không chạy CNN-GRU, BiRNN, nên bảng không có các dòng [LIME] và các dòng CNN-GRU, BiRNN của Table 5.

GMB gộp AUC của 10 cộng đồng; cộng đồng mà bản AAAI gọi là "LGBTQ" mang tên "Homosexual" trong dữ liệu HateXplain (và trong `bias_scores.json`).

| Mô hình [Attn] | seed (3 lớp/2 lớp) | Acc | Macro F1 | AUROC | GMB-Sub | GMB-BPSN | GMB-BNSP | IOU F1 | Token F1 | AUPRC | Comp. | Suff. | Δ F1 | Δ AUROC | §8 hiệu năng |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| birnn_attn | 3/3 | 0.613 ± 0.006 | 0.600 ± 0.008 | 0.787 ± 0.005 | 0.670 ± 0.040 | 0.630 ± 0.023 | 0.658 ± 0.023 | 0.168 ± 0.009 | 0.368 ± 0.008 | 0.637 ± 0.011 | 0.270 ± 0.013 | 0.004 ± 0.004 | -0.014 | -0.008 | đạt |
| ↳ bài báo (Table 5) | – | 0.621 | 0.614 | 0.795 | 0.653 | 0.662 | 0.668 | 0.167 | 0.369 | 0.643 | 0.278 | 0.001 |  |  |  |
| ↳ notebook repo | – | – | – | – | 0.666 | 0.618 | 0.650 | – | – | – | – | – |  |  |  |
| birnn_hatexplain (λ=100) | 3/3 | 0.640 ± 0.010 | 0.624 ± 0.009 | 0.806 ± 0.008 | 0.712 ± 0.010 | 0.619 ± 0.018 | 0.706 ± 0.007 | 0.227 ± 0.002 | 0.504 ± 0.003 | 0.841 ± 0.005 | 0.277 ± 0.079 | 0.030 ± 0.026 | -0.005 | +0.001 | đạt |
| ↳ bài báo (Table 5) | – | 0.629 | 0.629 | 0.805 | 0.691 | 0.636 | 0.674 | 0.222 | 0.506 | 0.841 | 0.281 | 0.039 |  |  |  |
| ↳ notebook repo | – | – | 0.639 | 0.820 | 0.603 | 0.487 | 0.699 | 0.228 | 0.507 | 0.838 | 0.290 | 0.001 |  |  |  |
| bert | 3/3 | 0.697 ± 0.003 | 0.680 ± 0.010 | 0.853 ± 0.002 | 0.728 ± 0.041 | 0.692 ± 0.035 | 0.790 ± 0.006 | 0.110 ± 0.020 | 0.387 ± 0.058 | 0.576 ± 0.068 | 0.382 ± 0.116 | 0.195 ± 0.118 | +0.006 | +0.010 | đạt |
| ↳ bài báo (Table 5) | – | 0.690 | 0.674 | 0.843 | 0.762 | 0.709 | 0.757 | 0.130 | 0.497 | 0.778 | 0.447 | 0.057 |  |  |  |
| ↳ notebook repo | – | – | – | – | 0.757 | 0.677 | 0.764 | – | – | – | – | – |  |  |  |
| bert_hatexplain (λ=100) | 3/3 | 0.686 ± 0.001 | 0.680 ± 0.002 | 0.849 ± 0.002 | 0.797 ± 0.013 | 0.740 ± 0.026 | 0.797 ± 0.009 | 0.142 ± 0.003 | 0.561 ± 0.010 | 0.863 ± 0.011 | 0.557 ± 0.041 | 0.058 ± 0.017 | -0.007 | -0.002 | đạt |
| ↳ bài báo (Table 5) | – | 0.698 | 0.687 | 0.851 | 0.807 | 0.745 | 0.763 | 0.120 | 0.411 | 0.626 | 0.424 | 0.160 |  |  |  |
| bert_hatexplain (λ=0.001) | 3/3 | 0.693 ± 0.015 | 0.683 ± 0.012 | 0.851 ± 0.005 | 0.784 ± 0.022 | 0.747 ± 0.004 | 0.788 ± 0.018 | 0.122 ± 0.014 | 0.413 ± 0.029 | 0.627 ± 0.025 | 0.441 ± 0.052 | 0.195 ± 0.102 | – | – | – (so với notebook) |
| ↳ notebook repo | – | – | – | – | 0.780 | 0.699 | 0.780 | – | – | – | – | – |  |  |  |
| bert_hatexplain_released | 1/0 | 0.674 ± – | 0.667 ± – | 0.846 ± – | – | – | – | 0.138 ± – | 0.466 ± – | 0.714 ± – | 0.399 ± – | 0.039 ± – | -0.020 | -0.005 | – (1 checkpoint) |
| ↳ bài báo (Table 5) | – | 0.698 | 0.687 | 0.851 | 0.807 | 0.745 | 0.763 | 0.120 | 0.411 | 0.626 | 0.424 | 0.160 |  |  |  |

## Kiểm tra cùng chiều (spec §8: giải thích và bias)

Δ = hiệu của hai trung bình seed (mô hình HateXplain trừ mô hình đối chứng), mỗi trung bình làm tròn 3 chữ số như bài báo; `Δ bài báo` là hiệu tương ứng trong Table 5. `CI 95% của Δ` là khoảng Welch t của hiệu hai trung bình qua các seed (`scipy.stats.ttest_ind` với `equal_var=False`, trên số chưa làm tròn). `Kết luận`: `cùng chiều` khi CI không chứa 0 và cùng dấu với Δ bài báo; `ngược chiều` khi CI không chứa 0 và khác dấu; `không phân biệt được với nhiễu seed` khi CI chứa 0; `không đủ seed` khi một bên có dưới 2 seed (`n=` số seed của hai bên); `bài báo không chênh` khi Δ bài báo bằng 0. Tiêu chí của §8 là Token F1 và AUPRC cho BiRNN (mô hình HateXplain hơn đối chứng) và ba cột GMB cho BERT (BERT-HateXplain ≥ BERT: Δ bằng 0 cũng đạt, ghi `đạt (≥): không chênh`); các cột ERASER khác chỉ để tham khảo. Suff. ↓: thấp hơn là tốt hơn, nên Δ dương của Suff. (ở bài báo cũng như ở đây) nghĩa là mô hình HateXplain kém hơn; `cùng chiều` chỉ nói hai dấu trùng nhau.

| So sánh | Độ đo | HateXplain | Đối chứng | Δ | CI 95% của Δ | Δ bài báo | Kết luận |
|---|---|---|---|---|---|---|---|
| birnn_hatexplain (λ=100) − birnn_attn | Token F1 | 0.504 ± 0.003 | 0.368 ± 0.008 | +0.136 | [+0.118, +0.154] | +0.137 | cùng chiều |
| birnn_hatexplain (λ=100) − birnn_attn | AUPRC | 0.841 ± 0.005 | 0.637 ± 0.011 | +0.204 | [+0.180, +0.228] | +0.198 | cùng chiều |
| birnn_hatexplain (λ=100) − birnn_attn | IOU F1 (tham khảo) | 0.227 ± 0.002 | 0.168 ± 0.009 | +0.059 | [+0.038, +0.080] | +0.055 | cùng chiều |
| birnn_hatexplain (λ=100) − birnn_attn | Comp. (tham khảo) | 0.277 ± 0.079 | 0.270 ± 0.013 | +0.007 | [-0.182, +0.196] | +0.003 | không phân biệt được với nhiễu seed |
| birnn_hatexplain (λ=100) − birnn_attn | Suff. ↓ (thấp hơn là tốt hơn; tham khảo) | 0.030 ± 0.026 | 0.004 ± 0.004 | +0.026 | [-0.035, +0.088] | +0.038 | không phân biệt được với nhiễu seed |
| bert_hatexplain (λ=100) − bert | GMB-Sub | 0.797 ± 0.013 | 0.728 ± 0.041 | +0.069 | [-0.022, +0.159] | +0.045 | không phân biệt được với nhiễu seed |
| bert_hatexplain (λ=100) − bert | GMB-BPSN | 0.740 ± 0.026 | 0.692 ± 0.035 | +0.048 | [-0.023, +0.120] | +0.036 | không phân biệt được với nhiễu seed |
| bert_hatexplain (λ=100) − bert | GMB-BNSP | 0.797 ± 0.009 | 0.790 ± 0.006 | +0.007 | [-0.012, +0.026] | +0.006 | không phân biệt được với nhiễu seed |
