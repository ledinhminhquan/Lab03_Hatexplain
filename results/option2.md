# Option 2: sửa giám sát attention (spec §4)

Các arm, cùng cấu hình của biến thể HateXplain ở chế độ `faithful`: `as_run` là mã gốc (loss gốc, τ = 1); `b1_only` chỉ sửa B1 (CE đúng, τ = 1); `b2_only` chỉ sửa B2 (loss gốc, τ = 0,2); `proposed` sửa cả hai (CE, τ = 0,2). λ = 100, trừ khối độ nhạy và khối có điều kiện. Ô `mean ± std` qua seed (std mẫu, ddof=1; `(n=k)` khi chỉ k lượt có số này); `chưa chạy` là nhóm chưa có lượt nào, `–` là số lượt không có.

Δ là hiệu hai trung bình seed. `CI 95% của Δ`: `ghép cặp` là bootstrap ghép cặp theo bài test (1.000 lần lấy mẫu lại, seed 0): cùng một mẫu bài cho mọi bên; mỗi mẫu tính độ đo cho từng seed, lấy trung bình qua seed rồi lấy hiệu. `Welch qua seed` là khoảng Welch t của hiệu hai trung bình qua seed, cho độ đo không tính được theo từng bài (AUROC, IOU F1, GMB). Suff. ↓: thấp hơn là tốt hơn.

Quy tắc §4.4 (đăng ký trước; 3 lớp, 3 seed mỗi bên) đọc CI ghép cặp của ba hiệu. Một hiệu *tăng* khi nó dương và CI nằm hẳn trên 0, *giảm* khi nó âm và CI nằm hẳn dưới 0; CI chạm 0 thì không tăng cũng không giảm. Macro F1 *không kém hơn* khi cận dưới CI > −0,01. Chỉ nhãn `cải thiện` được đăng ký: Token F1 tăng, AUPRC tăng và Macro F1 không kém hơn, tức là đạt §4.4. Ba nhãn còn lại chỉ để mô tả, đều không đạt §4.4, và nói phần nào không đạt: `đánh đổi` khi Token F1 và AUPRC đều tăng nhưng cận dưới CI của Macro F1 ≤ −0,01 và cận trên < 0 (Macro F1 thấp hơn có ý nghĩa); `xấu đi` khi Token F1 và AUPRC đều giảm, hoặc khi cận trên CI của Macro F1 < −0,01 mà Token F1 và AUPRC không cùng tăng; `không đủ bằng chứng` là mọi trường hợp còn lại, kể cả khi Token F1 và AUPRC đều tăng mà CI của Macro F1 có cận dưới ≤ −0,01 nhưng cận trên ≥ 0 (chưa chứng tỏ được Macro F1 không kém hơn, cũng chưa thấy nó thấp hơn). Dòng kết luận ghi nhãn, kết quả đăng ký ngay sau nó (đạt §4.4, hoặc không đạt §4.4 kèm các điều kiện không đạt) và CI của ba hiệu. Faithfulness và GMB chỉ báo cáo kèm CI.

## BiRNN-HateXplain (`birnn_hatexplain`)

### So sánh chính: proposed − as_run (λ = 100)

| Độ đo | Lớp | as_run | proposed | Δ | CI 95% của Δ | Loại CI |
|---|---|---|---|---|---|---|
| Acc | 3 | 0.640 ± 0.010 | 0.603 ± 0.030 | -0.037 | [-0.051, -0.024] | ghép cặp |
| Macro F1 | 3 | 0.624 ± 0.009 | 0.596 ± 0.023 | -0.029 | [-0.042, -0.015] | ghép cặp |
| AUROC | 3 | 0.806 ± 0.008 | 0.792 ± 0.004 | -0.015 | [-0.031, +0.002] | Welch qua seed |
| IOU F1 | 3 | 0.227 ± 0.002 | 0.225 ± 0.003 | -0.001 | [-0.008, +0.006] | Welch qua seed |
| Token F1 | 3 | 0.504 ± 0.003 | 0.509 ± 0.006 | +0.005 | [+0.001, +0.009] | ghép cặp |
| AUPRC | 3 | 0.841 ± 0.005 | 0.849 ± 0.008 | +0.008 | [+0.003, +0.014] | ghép cặp |
| Comp. | 3 | 0.277 ± 0.079 | 0.214 ± 0.034 | -0.064 | [-0.074, -0.054] | ghép cặp |
| Suff. ↓ | 3 | 0.030 ± 0.026 | -0.021 ± 0.023 | -0.051 | [-0.057, -0.045] | ghép cặp |
| Comp. (bỏ bài rỗng) | 3 | 0.266 ± 0.079 | 0.195 ± 0.033 | -0.071 | [-0.081, -0.061] | ghép cặp |
| Suff. ↓ (bỏ bài rỗng) | 3 | 0.032 ± 0.027 | -0.022 ± 0.024 | -0.055 | [-0.061, -0.048] | ghép cặp |
| GMB-Sub | 2 | 0.712 ± 0.010 | 0.693 ± 0.006 | -0.019 | [-0.040, +0.002] | Welch qua seed |
| GMB-BPSN | 2 | 0.619 ± 0.018 | 0.595 ± 0.031 | -0.024 | [-0.087, +0.039] | Welch qua seed |
| GMB-BNSP | 2 | 0.706 ± 0.007 | 0.718 ± 0.008 | +0.013 | [-0.004, +0.029] | Welch qua seed |
| Macro F1 Davidson | 3 | 0.351 ± 0.019 | 0.424 ± 0.019 | +0.073 | [+0.056, +0.092] | ghép cặp |
| Macro F1 Davidson (không rt/<url>) | 3 | 0.382 ± 0.028 | 0.440 ± 0.012 | +0.058 | [+0.037, +0.082] | ghép cặp |
| Macro F1 nhị phân Davidson | 2 | 0.340 ± 0.017 | 0.458 ± 0.043 | +0.118 | [+0.107, +0.129] | ghép cặp |

Kết luận §4.4: **đánh đổi**, không đạt §4.4 vì cận dưới CI của Macro F1 ≤ −0,01 (Macro F1 -0.029 [-0.042, -0.015], Token F1 +0.005 [+0.001, +0.009], AUPRC +0.008 [+0.003, +0.014])

### Thiết kế 2×2 (3 lớp, λ = 100)

Bốn arm (mean ± std qua seed), rồi tác dụng của từng sửa: Δ và CI 95% ghép cặp. Tác dụng chính lấy trung bình qua hai mức của sửa kia; tương tác là tác dụng của B1 khi đã sửa B2 trừ tác dụng của B1 khi chưa sửa. Không tuyên bố gì ngoài những gì CI cho phép.

| Arm | att_loss | τ | seed | Acc | Macro F1 | AUROC | IOU F1 | Token F1 | AUPRC | Comp. | Suff. ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| as_run | faithful | 1 | 3 | 0.640 ± 0.010 | 0.624 ± 0.009 | 0.806 ± 0.008 | 0.227 ± 0.002 | 0.504 ± 0.003 | 0.841 ± 0.005 | 0.277 ± 0.079 | 0.030 ± 0.026 |
| b1_only | ce | 1 | 3 | 0.627 ± 0.003 | 0.617 ± 0.004 | 0.798 ± 0.004 | 0.230 ± 0.002 | 0.516 ± 0.002 | 0.861 ± 0.003 | 0.300 ± 0.040 | 0.026 ± 0.016 |
| b2_only | faithful | 0.2 | 3 | 0.628 ± 0.013 | 0.620 ± 0.011 | 0.793 ± 0.006 | 0.223 ± 0.002 | 0.490 ± 0.001 | 0.823 ± 0.003 | 0.236 ± 0.029 | -0.003 ± 0.008 |
| proposed | ce | 0.2 | 3 | 0.603 ± 0.030 | 0.596 ± 0.023 | 0.792 ± 0.004 | 0.225 ± 0.003 | 0.509 ± 0.006 | 0.849 ± 0.008 | 0.214 ± 0.034 | -0.021 ± 0.023 |

| Tác dụng | Công thức | Macro F1 | Token F1 | AUPRC | Comp. | Suff. ↓ |
|---|---|---|---|---|---|---|
| B1 (chính) | ½(b1_only + proposed) − ½(as_run + b2_only) | -0.016 [-0.027, -0.005] | +0.015 [+0.011, +0.019] | +0.023 [+0.018, +0.028] | +0.001 [-0.007, +0.008] | -0.011 [-0.017, -0.006] |
| B2 (chính) | ½(b2_only + proposed) − ½(as_run + b1_only) | -0.013 [-0.025, -0.001] | -0.010 [-0.014, -0.007] | -0.015 [-0.019, -0.011] | -0.064 [-0.072, -0.055] | -0.040 [-0.046, -0.034] |
| Tương tác B1×B2 | proposed − b1_only − b2_only + as_run | -0.017 [-0.037, +0.001] | +0.008 [+0.002, +0.014] | +0.006 [-0.001, +0.013] | -0.045 [-0.058, -0.032] | -0.014 [-0.024, -0.005] |
| B1 khi τ = 1 | b1_only − as_run | -0.007 [-0.020, +0.006] | +0.011 [+0.007, +0.016] | +0.020 [+0.014, +0.026] | +0.023 [+0.013, +0.032] | -0.004 [-0.013, +0.005] |
| B1 khi τ = 0,2 | proposed − b2_only | -0.024 [-0.040, -0.008] | +0.019 [+0.014, +0.025] | +0.026 [+0.019, +0.033] | -0.022 [-0.034, -0.011] | -0.018 [-0.024, -0.012] |
| B2 với loss gốc | b2_only − as_run | -0.004 [-0.019, +0.010] | -0.014 [-0.019, -0.009] | -0.018 [-0.025, -0.012] | -0.042 [-0.053, -0.031] | -0.033 [-0.040, -0.026] |
| B2 với CE | proposed − b1_only | -0.021 [-0.037, -0.006] | -0.006 [-0.010, -0.003] | -0.012 [-0.016, -0.007] | -0.086 [-0.097, -0.075] | -0.047 [-0.056, -0.038] |

### Độ nhạy λ (seed 42, 3 lớp)

Lượt seed 42 của lưới λ: val macro-F1 của epoch được giữ (cơ sở chọn λ*) và các độ đo test.

| Arm | λ | Val macro F1 | Acc | Macro F1 | AUROC | IOU F1 | Token F1 | AUPRC | Comp. | Suff. ↓ | Macro F1 Davidson |
|---|---|---|---|---|---|---|---|---|---|---|---|
| as_run | 1 | 0.619 | 0.636 | 0.615 | 0.801 | 0.211 | 0.447 | 0.752 | 0.233 | 0.015 | 0.303 |
| as_run | 10 | 0.627 | 0.639 | 0.623 | 0.805 | 0.224 | 0.480 | 0.808 | 0.245 | 0.017 | 0.308 |
| as_run | 100 | 0.610 | 0.628 | 0.614 | 0.800 | 0.225 | 0.501 | 0.836 | 0.360 | 0.051 | 0.371 |
| proposed | 1 | 0.622 | 0.646 | 0.626 | 0.812 | 0.228 | 0.505 | 0.844 | 0.212 | -0.018 | 0.296 |
| proposed | 10 | 0.598 | 0.628 | 0.609 | 0.799 | 0.232 | 0.513 | 0.854 | 0.168 | -0.013 | 0.311 |
| proposed | 100 | 0.597 | 0.577 | 0.570 | 0.787 | 0.224 | 0.507 | 0.849 | 0.248 | -0.045 | 0.426 |

### Chọn λ* trên val

λ* của mỗi arm là λ của lưới {1, 10, 100} có val macro-F1 cao nhất trên lượt seed 42, 3 lớp; hoà thì ưu tiên λ = 100, rồi λ lớn hơn (luật của `selection`). λ* được tính lại ở đây từ các lượt của lưới trong mọi thư mục `--runs`, không đọc test; bản ghi `lambda_selection.json` tìm thấy phải khớp, không thì `hx table` báo lỗi.

| Arm | λ = 1 | λ = 10 | λ = 100 | λ* | Bản ghi |
|---|---|---|---|---|---|
| as_run | 0.619 | 0.627 | 0.610 | 10 | khớp `results/opt2_birnn_best/lambda_selection.json` |
| proposed | 0.622 | 0.598 | 0.597 | 1 | khớp `results/opt2_birnn_best/lambda_selection.json` |

### Khối có điều kiện: so sánh ở λ* (phân tích phụ)

Phân tích phụ: mỗi arm ở λ* của nó, proposed (λ = 1) − as_run (λ = 10). Quy tắc §4.4 vẫn áp dụng ở λ = 100 (so sánh chính); dòng dưới chỉ là phân tích phụ, đăng ký trước như khối có điều kiện.

| Độ đo | Lớp | as_run (λ = 10) | proposed (λ = 1) | Δ | CI 95% của Δ | Loại CI |
|---|---|---|---|---|---|---|
| Acc | 3 | 0.643 ± 0.006 | 0.645 ± 0.002 | +0.002 | [-0.010, +0.014] | ghép cặp |
| Macro F1 | 3 | 0.628 ± 0.004 | 0.632 ± 0.007 | +0.004 | [-0.008, +0.016] | ghép cặp |
| AUROC | 3 | 0.806 ± 0.006 | 0.813 ± 0.001 | +0.008 | [-0.006, +0.021] | Welch qua seed |
| IOU F1 | 3 | 0.223 ± 0.001 | 0.230 ± 0.003 | +0.006 | [-0.000, +0.013] | Welch qua seed |
| Token F1 | 3 | 0.479 ± 0.003 | 0.508 ± 0.003 | +0.029 | [+0.024, +0.034] | ghép cặp |
| AUPRC | 3 | 0.801 ± 0.007 | 0.848 ± 0.004 | +0.047 | [+0.040, +0.054] | ghép cặp |
| Comp. | 3 | 0.276 ± 0.030 | 0.214 ± 0.006 | -0.062 | [-0.069, -0.054] | ghép cặp |
| Suff. ↓ | 3 | 0.011 ± 0.006 | -0.023 ± 0.006 | -0.034 | [-0.040, -0.030] | ghép cặp |
| Comp. (bỏ bài rỗng) | 3 | 0.262 ± 0.026 | 0.201 ± 0.005 | -0.061 | [-0.069, -0.054] | ghép cặp |
| Suff. ↓ (bỏ bài rỗng) | 3 | 0.012 ± 0.007 | -0.025 ± 0.006 | -0.037 | [-0.043, -0.031] | ghép cặp |
| GMB-Sub | 2 | 0.702 ± 0.026 | 0.696 ± 0.012 | -0.006 | [-0.060, +0.049] | Welch qua seed |
| GMB-BPSN | 2 | 0.616 ± 0.014 | 0.589 ± 0.043 | -0.027 | [-0.122, +0.068] | Welch qua seed |
| GMB-BNSP | 2 | 0.713 ± 0.009 | 0.716 ± 0.008 | +0.002 | [-0.017, +0.022] | Welch qua seed |
| Macro F1 Davidson | 3 | 0.350 ± 0.048 | 0.356 ± 0.052 | +0.006 | [-0.008, +0.022] | ghép cặp |
| Macro F1 Davidson (không rt/<url>) | 3 | 0.395 ± 0.053 | 0.387 ± 0.052 | -0.008 | [-0.025, +0.010] | ghép cặp |
| Macro F1 nhị phân Davidson | 2 | 0.371 ± 0.003 | 0.377 ± 0.054 | +0.006 | [-0.001, +0.014] | ghép cặp |

Kết luận §4.4 (phân tích phụ): **cải thiện**, đạt §4.4 (Macro F1 +0.004 [-0.008, +0.016], Token F1 +0.029 [+0.024, +0.034], AUPRC +0.047 [+0.040, +0.054])

### Thống kê attention (bài toxic của test, 3 lớp)

Trung bình trên các bài toxic của test (nats), từ `explanations_top5.jsonl`: a là attention của giải thích (BERT: trung bình 12 head của hàng [CLS]), g là GT của chính lượt (τ trong cấu hình) trên các vị trí mô hình thấy, rationale là hợp các mask của người gán (ground truth ERASER). KL(g‖a) là phần của CE mà huấn luyện có thể bớt; max g là trọng số GT lớn nhất (spec §4.1).

| Arm | λ | seed | H(a) | H(g) | KL(g‖a) | Khối lượng trên rationale | max g |
|---|---|---|---|---|---|---|---|
| as_run | 100 | 3 | 2.190 ± 0.142 | 2.905 ± 0.000 | 0.612 ± 0.174 | 0.681 ± 0.027 | 0.119 ± 0.000 |
| b1_only | 100 | 3 | 2.934 ± 0.001 | 2.905 ± 0.000 | 0.020 ± 0.001 | 0.419 ± 0.002 | 0.119 ± 0.000 |
| b2_only | 100 | 3 | 0.746 ± 0.072 | 1.851 ± 0.000 | 1.991 ± 0.232 | 0.894 ± 0.005 | 0.443 ± 0.000 |
| proposed | 100 | 3 | 2.650 ± 0.022 | 1.851 ± 0.000 | 0.499 ± 0.010 | 0.571 ± 0.008 | 0.443 ± 0.000 |
| unsupervised | 0 | 3 | 1.543 ± 0.110 | 2.905 ± 0.000 | 1.545 ± 0.236 | 0.709 ± 0.018 | 0.119 ± 0.000 |

#### Bài normal của test

Từ `attention_normal.jsonl`: so với phân phối đều u trên các vị trí của bài, là GT của bài normal ở chế độ faithful. `chưa chạy` là lượt được giải thích trước khi có tệp này.

| Arm | λ | seed | Phạm vi | H(a) | ln n | KL(u‖a) |
|---|---|---|---|---|---|---|
| as_run | 100 | 3 | giải thích | 2.576 ± 0.071 | 2.924 ± 0.000 | 0.351 ± 0.085 |
| b1_only | 100 | 3 | giải thích | 2.921 ± 0.000 | 2.924 ± 0.000 | 0.002 ± 0.000 |
| b2_only | 100 | 3 | giải thích | 1.447 ± 0.165 | 2.924 ± 0.000 | 2.249 ± 0.422 |
| proposed | 100 | 3 | giải thích | 2.828 ± 0.017 | 2.924 ± 0.000 | 0.083 ± 0.015 |
| unsupervised | 0 | 3 | giải thích | 1.989 ± 0.100 | 2.924 ± 0.000 | 1.116 ± 0.187 |

### Loss attention khi huấn luyện (3 lớp, λ = 100)

Trung bình qua seed của `train_loss_att` (trước λ) theo epoch. Với arm ce (b1_only, proposed), loss của một bài là H(g) + KL(g‖a), nên KL = `train_loss_att` − sàn với sàn là H(g) trung bình (bài bị cắt ở max_length, khối lượng GT còn thấy s < 1: H(g) + s·ln s + s·KL(g/s‖a), sàn H(g) + s·ln s). Sàn tính theo batch của chính lượt: cùng seed và batch size, mỗi epoch rút sampler một lần như khi huấn luyện (torch của máy này). Arm loss gốc (as_run, b2_only) không có sàn H(g), nên không trừ.

| Arm | Đại lượng | epoch 1 | epoch 2 | epoch 3 | epoch 4 | epoch 5 |
|---|---|---|---|---|---|---|
| as_run | train_loss_att | 2.9468 | 2.9456 | 2.9453 | 2.9450 | 2.9447 |
| b1_only | train_loss_att | 2.9466 | 2.9452 | 2.9448 | 2.9444 | 2.9440 |
| b1_only | sàn H̄(g) (theo batch) | 2.9288 | 2.9288 | 2.9288 | 2.9289 | 2.9288 |
| b1_only | KL = loss − sàn | 0.0179 | 0.0164 | 0.0159 | 0.0155 | 0.0152 |
| b2_only | train_loss_att | 2.8781 | 2.8657 | 2.8633 | 2.8606 | 2.8597 |
| proposed | train_loss_att | 2.7999 | 2.7642 | 2.7516 | 2.7365 | 2.7268 |
| proposed | sàn H̄(g) (theo batch) | 2.3191 | 2.3192 | 2.3192 | 2.3193 | 2.3192 |
| proposed | KL = loss − sàn | 0.4808 | 0.4450 | 0.4324 | 0.4172 | 0.4076 |

## BERT-HateXplain (`bert_hatexplain`)

### So sánh chính: proposed − as_run (λ = 100)

| Độ đo | Lớp | as_run | proposed | Δ | CI 95% của Δ | Loại CI |
|---|---|---|---|---|---|---|
| Acc | 3 | 0.686 ± 0.001 | 0.685 ± 0.006 | -0.002 | [-0.012, +0.010] | ghép cặp |
| Macro F1 | 3 | 0.680 ± 0.002 | 0.679 ± 0.006 | -0.001 | [-0.012, +0.010] | ghép cặp |
| AUROC | 3 | 0.849 ± 0.002 | 0.848 ± 0.002 | -0.002 | [-0.005, +0.002] | Welch qua seed |
| IOU F1 | 3 | 0.142 ± 0.003 | 0.148 ± 0.002 | +0.006 | [-0.001, +0.013] | Welch qua seed |
| Token F1 | 3 | 0.561 ± 0.010 | 0.593 ± 0.001 | +0.032 | [+0.026, +0.037] | ghép cặp |
| AUPRC | 3 | 0.863 ± 0.011 | 0.914 ± 0.002 | +0.051 | [+0.045, +0.057] | ghép cặp |
| Comp. | 3 | 0.557 ± 0.041 | 0.535 ± 0.029 | -0.022 | [-0.032, -0.010] | ghép cặp |
| Suff. ↓ | 3 | 0.058 ± 0.017 | 0.061 ± 0.016 | +0.003 | [-0.006, +0.012] | ghép cặp |
| Comp. (bỏ bài rỗng) | 3 | 0.557 ± 0.041 | 0.534 ± 0.029 | -0.023 | [-0.033, -0.012] | ghép cặp |
| Suff. ↓ (bỏ bài rỗng) | 3 | 0.058 ± 0.017 | 0.061 ± 0.016 | +0.003 | [-0.006, +0.012] | ghép cặp |
| GMB-Sub | 2 | 0.797 ± 0.013 | 0.754 ± 0.024 | -0.043 | [-0.094, +0.008] | Welch qua seed |
| GMB-BPSN | 2 | 0.740 ± 0.026 | 0.701 ± 0.001 | -0.039 | [-0.103, +0.025] | Welch qua seed |
| GMB-BNSP | 2 | 0.797 ± 0.009 | 0.782 ± 0.003 | -0.015 | [-0.035, +0.006] | Welch qua seed |
| Macro F1 Davidson | 3 | 0.504 ± 0.008 | 0.494 ± 0.032 | -0.010 | [-0.027, +0.004] | ghép cặp |
| Macro F1 Davidson (không rt/<url>) | 3 | 0.493 ± 0.013 | 0.486 ± 0.021 | -0.007 | [-0.029, +0.013] | ghép cặp |
| Macro F1 nhị phân Davidson | 2 | 0.577 ± 0.048 | 0.532 ± 0.060 | -0.045 | [-0.053, -0.037] | ghép cặp |

Kết luận §4.4: **không đủ bằng chứng**, không đạt §4.4 vì cận dưới CI của Macro F1 ≤ −0,01 (Macro F1 -0.001 [-0.012, +0.010], Token F1 +0.032 [+0.026, +0.037], AUPRC +0.051 [+0.045, +0.057])

### Thiết kế 2×2 (3 lớp, λ = 100)

Bốn arm (mean ± std qua seed), rồi tác dụng của từng sửa: Δ và CI 95% ghép cặp. Tác dụng chính lấy trung bình qua hai mức của sửa kia; tương tác là tác dụng của B1 khi đã sửa B2 trừ tác dụng của B1 khi chưa sửa. Không tuyên bố gì ngoài những gì CI cho phép.

| Arm | att_loss | τ | seed | Acc | Macro F1 | AUROC | IOU F1 | Token F1 | AUPRC | Comp. | Suff. ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| as_run | faithful | 1 | 3 | 0.686 ± 0.001 | 0.680 ± 0.002 | 0.849 ± 0.002 | 0.142 ± 0.003 | 0.561 ± 0.010 | 0.863 ± 0.011 | 0.557 ± 0.041 | 0.058 ± 0.017 |
| b1_only | ce | 1 | 3 | 0.686 ± 0.003 | 0.680 ± 0.003 | 0.853 ± 0.001 | 0.149 ± 0.000 | 0.599 ± 0.001 | 0.923 ± 0.001 | 0.548 ± 0.026 | 0.065 ± 0.011 |
| b2_only | faithful | 0.2 | 3 | 0.671 ± 0.009 | 0.667 ± 0.009 | 0.840 ± 0.001 | 0.142 ± 0.000 | 0.549 ± 0.013 | 0.847 ± 0.018 | 0.520 ± 0.015 | 0.040 ± 0.001 |
| proposed | ce | 0.2 | 3 | 0.685 ± 0.006 | 0.679 ± 0.006 | 0.848 ± 0.002 | 0.148 ± 0.002 | 0.593 ± 0.001 | 0.914 ± 0.002 | 0.535 ± 0.029 | 0.061 ± 0.016 |

| Tác dụng | Công thức | Macro F1 | Token F1 | AUPRC | Comp. | Suff. ↓ |
|---|---|---|---|---|---|---|
| B1 (chính) | ½(b1_only + proposed) − ½(as_run + b2_only) | +0.006 [-0.004, +0.016] | +0.041 [+0.035, +0.046] | +0.064 [+0.058, +0.070] | +0.003 [-0.007, +0.014] | +0.014 [+0.006, +0.022] |
| B2 (chính) | ½(b2_only + proposed) − ½(as_run + b1_only) | -0.008 [-0.015, -0.000] | -0.009 [-0.012, -0.006] | -0.013 [-0.016, -0.010] | -0.025 [-0.032, -0.018] | -0.011 [-0.017, -0.005] |
| Tương tác B1×B2 | proposed − b1_only − b2_only + as_run | +0.011 [-0.003, +0.025] | +0.007 [+0.001, +0.013] | +0.006 [-0.000, +0.013] | +0.023 [+0.009, +0.037] | +0.015 [+0.004, +0.028] |
| B1 khi τ = 1 | b1_only − as_run | +0.000 [-0.011, +0.012] | +0.037 [+0.031, +0.043] | +0.061 [+0.054, +0.067] | -0.008 [-0.019, +0.003] | +0.006 [-0.003, +0.017] |
| B1 khi τ = 0,2 | proposed − b2_only | +0.012 [-0.000, +0.025] | +0.044 [+0.038, +0.051] | +0.067 [+0.060, +0.074] | +0.015 [+0.002, +0.028] | +0.022 [+0.012, +0.032] |
| B2 với loss gốc | b2_only − as_run | -0.013 [-0.025, -0.003] | -0.012 [-0.017, -0.007] | -0.016 [-0.021, -0.011] | -0.037 [-0.047, -0.026] | -0.019 [-0.027, -0.011] |
| B2 với CE | proposed − b1_only | -0.002 [-0.011, +0.007] | -0.005 [-0.008, -0.002] | -0.010 [-0.013, -0.006] | -0.014 [-0.022, -0.006] | -0.003 [-0.012, +0.005] |

### Độ nhạy λ (seed 42, 3 lớp)

Lượt seed 42 của lưới λ: val macro-F1 của epoch được giữ (cơ sở chọn λ*) và các độ đo test.

| Arm | λ | Val macro F1 | Acc | Macro F1 | AUROC | IOU F1 | Token F1 | AUPRC | Comp. | Suff. ↓ | Macro F1 Davidson |
|---|---|---|---|---|---|---|---|---|---|---|---|
| as_run | 1 | 0.693 | 0.685 | 0.677 | 0.856 | 0.146 | 0.551 | 0.835 | 0.528 | 0.066 | 0.460 |
| as_run | 10 | 0.695 | 0.692 | 0.682 | 0.847 | 0.144 | 0.559 | 0.854 | 0.528 | 0.070 | 0.445 |
| as_run | 100 | 0.691 | 0.687 | 0.681 | 0.847 | 0.139 | 0.550 | 0.850 | 0.595 | 0.072 | 0.496 |
| proposed | 1 | 0.701 | 0.700 | 0.689 | 0.852 | 0.149 | 0.595 | 0.915 | 0.518 | 0.079 | 0.426 |
| proposed | 10 | 0.707 | 0.686 | 0.681 | 0.850 | 0.148 | 0.589 | 0.907 | 0.571 | 0.078 | 0.503 |
| proposed | 100 | 0.706 | 0.686 | 0.680 | 0.848 | 0.150 | 0.593 | 0.913 | 0.508 | 0.046 | 0.458 |

### Chọn λ* trên val

λ* của mỗi arm là λ của lưới {1, 10, 100} có val macro-F1 cao nhất trên lượt seed 42, 3 lớp; hoà thì ưu tiên λ = 100, rồi λ lớn hơn (luật của `selection`). λ* được tính lại ở đây từ các lượt của lưới trong mọi thư mục `--runs`, không đọc test; bản ghi `lambda_selection_bert_hatexplain.json` tìm thấy phải khớp, không thì `hx table` báo lỗi.

| Arm | λ = 1 | λ = 10 | λ = 100 | λ* | Bản ghi |
|---|---|---|---|---|---|
| as_run | 0.693 | 0.695 | 0.691 | 10 | khớp `results/opt2_bert_best/lambda_selection_bert_hatexplain.json` |
| proposed | 0.701 | 0.707 | 0.706 | 10 | khớp `results/opt2_bert_best/lambda_selection_bert_hatexplain.json` |

### Khối có điều kiện: so sánh ở λ* (phân tích phụ)

Phân tích phụ: mỗi arm ở λ* của nó, proposed (λ = 10) − as_run (λ = 10). Quy tắc §4.4 vẫn áp dụng ở λ = 100 (so sánh chính); dòng dưới chỉ là phân tích phụ, đăng ký trước như khối có điều kiện.

| Độ đo | Lớp | as_run (λ = 10) | proposed (λ = 10) | Δ | CI 95% của Δ | Loại CI |
|---|---|---|---|---|---|---|
| Acc | 3 | 0.696 ± 0.008 | 0.692 ± 0.006 | -0.004 | [-0.015, +0.008] | ghép cặp |
| Macro F1 | 3 | 0.688 ± 0.009 | 0.685 ± 0.003 | -0.003 | [-0.015, +0.009] | ghép cặp |
| AUROC | 3 | 0.854 ± 0.006 | 0.850 ± 0.002 | -0.004 | [-0.017, +0.010] | Welch qua seed |
| IOU F1 | 3 | 0.148 ± 0.004 | 0.148 ± 0.000 | -0.000 | [-0.009, +0.008] | Welch qua seed |
| Token F1 | 3 | 0.573 ± 0.012 | 0.592 ± 0.003 | +0.019 | [+0.013, +0.024] | ghép cặp |
| AUPRC | 3 | 0.875 ± 0.019 | 0.911 ± 0.005 | +0.036 | [+0.029, +0.042] | ghép cặp |
| Comp. | 3 | 0.518 ± 0.040 | 0.552 ± 0.017 | +0.034 | [+0.023, +0.046] | ghép cặp |
| Suff. ↓ | 3 | 0.046 ± 0.024 | 0.069 ± 0.009 | +0.023 | [+0.014, +0.033] | ghép cặp |
| Comp. (bỏ bài rỗng) | 3 | 0.518 ± 0.040 | 0.551 ± 0.017 | +0.033 | [+0.023, +0.045] | ghép cặp |
| Suff. ↓ (bỏ bài rỗng) | 3 | 0.046 ± 0.024 | 0.069 ± 0.009 | +0.023 | [+0.014, +0.033] | ghép cặp |
| GMB-Sub | 2 | 0.791 ± 0.008 | 0.760 ± 0.009 | -0.031 | [-0.051, -0.011] | Welch qua seed |
| GMB-BPSN | 2 | 0.739 ± 0.015 | 0.700 ± 0.008 | -0.039 | [-0.071, -0.007] | Welch qua seed |
| GMB-BNSP | 2 | 0.795 ± 0.012 | 0.785 ± 0.003 | -0.010 | [-0.037, +0.017] | Welch qua seed |
| Macro F1 Davidson | 3 | 0.487 ± 0.044 | 0.487 ± 0.022 | +0.000 | [-0.016, +0.016] | ghép cặp |
| Macro F1 Davidson (không rt/<url>) | 3 | 0.482 ± 0.045 | 0.476 ± 0.018 | -0.006 | [-0.025, +0.014] | ghép cặp |
| Macro F1 nhị phân Davidson | 2 | 0.499 ± 0.063 | 0.554 ± 0.084 | +0.055 | [+0.046, +0.063] | ghép cặp |

Kết luận §4.4 (phân tích phụ): **không đủ bằng chứng**, không đạt §4.4 vì cận dưới CI của Macro F1 ≤ −0,01 (Macro F1 -0.003 [-0.015, +0.009], Token F1 +0.019 [+0.013, +0.024], AUPRC +0.036 [+0.029, +0.042])

### Thống kê attention (bài toxic của test, 3 lớp)

Trung bình trên các bài toxic của test (nats), từ `explanations_top5.jsonl`: a là attention của giải thích (BERT: trung bình 12 head của hàng [CLS]), g là GT của chính lượt (τ trong cấu hình) trên các vị trí mô hình thấy, rationale là hợp các mask của người gán (ground truth ERASER). KL(g‖a) là phần của CE mà huấn luyện có thể bớt; max g là trọng số GT lớn nhất (spec §4.1).

| Arm | λ | seed | H(a) | H(g) | KL(g‖a) | Khối lượng trên rationale | max g |
|---|---|---|---|---|---|---|---|
| as_run | 100 | 3 | 2.305 ± 0.141 | 3.169 ± 0.000 | 0.642 ± 0.157 | 0.778 ± 0.034 | 0.082 ± 0.000 |
| b1_only | 100 | 3 | 2.885 ± 0.041 | 3.169 ± 0.000 | 0.139 ± 0.022 | 0.621 ± 0.017 | 0.082 ± 0.000 |
| b2_only | 100 | 3 | 1.958 ± 0.038 | 2.163 ± 0.000 | 0.538 ± 0.016 | 0.834 ± 0.011 | 0.257 ± 0.000 |
| proposed | 100 | 3 | 2.658 ± 0.082 | 2.163 ± 0.000 | 0.321 ± 0.016 | 0.700 ± 0.027 | 0.257 ± 0.000 |
| unsupervised | 0 | 3 | 2.721 ± 0.238 | 3.169 ± 0.000 | 0.441 ± 0.184 | 0.489 ± 0.087 | 0.082 ± 0.000 |

Từng head được giám sát (hàng [CLS] ở lớp được giám sát; loss chỉ giám sát các head này) và trung bình của chúng.

| Arm | Phạm vi | H(a) | KL(g‖a) | Khối lượng trên rationale |
|---|---|---|---|---|
| as_run | head 1 | 1.607 ± 0.018 | 4.766 ± 0.446 | 0.905 ± 0.003 |
| as_run | head 2 | 1.603 ± 0.015 | 4.657 ± 0.406 | 0.907 ± 0.002 |
| as_run | head 3 | 1.601 ± 0.020 | 4.751 ± 0.396 | 0.906 ± 0.003 |
| as_run | head 4 | 1.600 ± 0.017 | 4.896 ± 0.378 | 0.906 ± 0.003 |
| as_run | head 5 | 1.602 ± 0.017 | 4.967 ± 0.427 | 0.906 ± 0.002 |
| as_run | head 6 | 1.599 ± 0.018 | 5.269 ± 0.510 | 0.906 ± 0.003 |
| as_run | TB 6 head | 1.602 ± 0.017 | 4.885 ± 0.426 | 0.906 ± 0.003 |
| b1_only | head 1 | 3.179 ± 0.002 | 0.014 ± 0.000 | 0.465 ± 0.002 |
| b1_only | head 2 | 3.179 ± 0.001 | 0.014 ± 0.000 | 0.465 ± 0.001 |
| b1_only | head 3 | 3.181 ± 0.002 | 0.014 ± 0.000 | 0.463 ± 0.002 |
| b1_only | head 4 | 3.180 ± 0.002 | 0.014 ± 0.000 | 0.464 ± 0.003 |
| b1_only | head 5 | 3.180 ± 0.001 | 0.014 ± 0.000 | 0.464 ± 0.001 |
| b1_only | head 6 | 3.181 ± 0.002 | 0.014 ± 0.000 | 0.463 ± 0.003 |
| b1_only | TB 6 head | 3.180 ± 0.000 | 0.014 ± 0.000 | 0.464 ± 0.001 |
| b2_only | head 1 | 1.130 ± 0.010 | 4.011 ± 0.352 | 0.954 ± 0.003 |
| b2_only | head 2 | 1.126 ± 0.015 | 3.875 ± 0.136 | 0.954 ± 0.003 |
| b2_only | head 3 | 1.125 ± 0.013 | 3.997 ± 0.340 | 0.955 ± 0.003 |
| b2_only | head 4 | 1.122 ± 0.018 | 4.282 ± 0.315 | 0.954 ± 0.003 |
| b2_only | head 5 | 1.126 ± 0.012 | 4.198 ± 0.214 | 0.954 ± 0.003 |
| b2_only | head 6 | 1.125 ± 0.019 | 4.442 ± 0.292 | 0.954 ± 0.004 |
| b2_only | TB 6 head | 1.126 ± 0.014 | 4.134 ± 0.270 | 0.954 ± 0.003 |
| proposed | head 1 | 2.467 ± 0.063 | 0.304 ± 0.002 | 0.754 ± 0.017 |
| proposed | head 2 | 2.459 ± 0.065 | 0.304 ± 0.003 | 0.756 ± 0.017 |
| proposed | head 3 | 2.454 ± 0.059 | 0.305 ± 0.002 | 0.757 ± 0.016 |
| proposed | head 4 | 2.455 ± 0.061 | 0.304 ± 0.002 | 0.757 ± 0.016 |
| proposed | head 5 | 2.467 ± 0.070 | 0.305 ± 0.001 | 0.754 ± 0.019 |
| proposed | head 6 | 2.461 ± 0.057 | 0.304 ± 0.001 | 0.755 ± 0.016 |
| proposed | TB 6 head | 2.460 ± 0.062 | 0.304 ± 0.002 | 0.756 ± 0.017 |
| unsupervised | head 1 | 2.032 ± 0.437 | 1.193 ± 0.491 | 0.418 ± 0.163 |
| unsupervised | head 2 | 2.217 ± 0.483 | 1.089 ± 0.658 | 0.490 ± 0.213 |
| unsupervised | head 3 | 2.668 ± 0.089 | 0.605 ± 0.080 | 0.392 ± 0.034 |
| unsupervised | head 4 | 2.451 ± 0.240 | 0.901 ± 0.287 | 0.514 ± 0.097 |
| unsupervised | head 5 | 2.577 ± 0.357 | 0.739 ± 0.419 | 0.490 ± 0.091 |
| unsupervised | head 6 | 2.052 ± 0.730 | 1.616 ± 1.285 | 0.619 ± 0.135 |
| unsupervised | TB 6 head | 2.333 ± 0.346 | 1.024 ± 0.510 | 0.487 ± 0.116 |

#### Bài normal của test

Từ `attention_normal.jsonl`: so với phân phối đều u trên các vị trí của bài, là GT của bài normal ở chế độ faithful. `chưa chạy` là lượt được giải thích trước khi có tệp này.

| Arm | λ | seed | Phạm vi | H(a) | ln n | KL(u‖a) |
|---|---|---|---|---|---|---|
| as_run | 100 | 3 | giải thích | 2.799 ± 0.091 | 3.149 ± 0.000 | 0.320 ± 0.099 |
| as_run | 100 | 3 | TB 6 head | 2.502 ± 0.062 | – | 1.495 ± 0.076 |
| b1_only | 100 | 3 | giải thích | 3.052 ± 0.019 | 3.149 ± 0.000 | 0.073 ± 0.014 |
| b1_only | 100 | 3 | TB 6 head | 3.142 ± 0.001 | – | 0.006 ± 0.000 |
| b2_only | 100 | 3 | giải thích | 2.415 ± 0.038 | 3.149 ± 0.000 | 0.667 ± 0.037 |
| b2_only | 100 | 3 | TB 6 head | 1.831 ± 0.036 | – | 4.453 ± 0.300 |
| proposed | 100 | 3 | giải thích | 2.992 ± 0.042 | 3.149 ± 0.000 | 0.123 ± 0.035 |
| proposed | 100 | 3 | TB 6 head | 2.961 ± 0.031 | – | 0.165 ± 0.030 |
| unsupervised | 0 | 3 | giải thích | 2.670 ± 0.159 | 3.149 ± 0.000 | 0.491 ± 0.169 |
| unsupervised | 0 | 3 | TB 6 head | 2.284 ± 0.230 | – | 1.021 ± 0.302 |

### Loss attention khi huấn luyện (3 lớp, λ = 100)

Trung bình qua seed của `train_loss_att` (trước λ) theo epoch. Với BERT, attention được giám sát là attention sau dropout, như mã gốc, nên `train_loss_att` của arm ce xấp xỉ 0,9·CE + 16,0 (6 head) và không được đọc như CE thuần: không trừ sàn. KL(g‖a) của attention ở chế độ eval nằm ở phần thống kê attention.

| Arm | Đại lượng | epoch 1 | epoch 2 | epoch 3 | epoch 4 | epoch 5 |
|---|---|---|---|---|---|---|
| as_run | train_loss_att | 19.1572 | 19.1416 | 19.1369 | 19.1352 | 19.1331 |
| b1_only | train_loss_att | 33.3771 | 33.1902 | 33.1849 | 33.2008 | 33.1855 |
| b2_only | train_loss_att | 18.7310 | 18.6174 | 18.5931 | 18.5780 | 18.5638 |
| proposed | train_loss_att | 31.8704 | 31.1564 | 30.9898 | 30.8186 | 30.6521 |
