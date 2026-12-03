# Phân tích lỗi

Mỗi nhóm là một cấu hình đã đăng ký với mọi seed của nó, như trong các bảng của `hx table`. Mỗi số là trung bình qua các lượt (seed) của nhóm, kèm std mẫu (ddof=1) khi nhóm có hơn một lượt; cột `seed` là số lượt có số đó. Ma trận nhầm lẫn: hàng là nhãn thật, cột là nhãn đoán (argmax của xác suất), mỗi ô là số bài trung bình qua seed. Nguồn: ma trận nhầm lẫn mà mỗi lượt ghi (`result.json`, `davidson_eval.json`), đối chiếu với tệp dự đoán theo bài khi lượt có tệp đó; AUC theo cộng đồng của `bias_scores.json`; số bài theo cộng đồng từ `dataset.json` và split chính thức; độ dài bài từ cache từ. Tệp này chỉ ghi số đếm, không ghi nội dung bài nào.

## 1. P/R/F1 từng lớp (HateXplain-test)

### 3 lớp

| Nhóm | seed | P hatespeech | R hatespeech | F1 hatespeech | P normal | R normal | F1 normal | P offensive | R offensive | F1 offensive | Số bài (hatespeech/normal/offensive) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birnn_attn | 3 | 0.714 ± 0.040 | 0.645 ± 0.028 | 0.676 ± 0.003 | 0.615 ± 0.011 | 0.719 ± 0.029 | 0.662 ± 0.009 | 0.499 ± 0.005 | 0.428 ± 0.031 | 0.461 ± 0.017 | 594/782/548 |
| birnn_hatexplain as_run (λ=100) | 3 | 0.735 ± 0.066 | 0.692 ± 0.055 | 0.709 ± 0.015 | 0.652 ± 0.023 | 0.748 ± 0.064 | 0.695 ± 0.018 | 0.514 ± 0.010 | 0.431 ± 0.003 | 0.469 ± 0.005 | 594/782/548 |
| birnn_hatexplain proposed (λ=100) | 3 | 0.711 ± 0.092 | 0.695 ± 0.085 | 0.695 ± 0.007 | 0.688 ± 0.060 | 0.610 ± 0.179 | 0.632 ± 0.064 | 0.446 ± 0.052 | 0.494 ± 0.131 | 0.459 ± 0.037 | 594/782/548 |
| birnn_hatexplain b1_only (λ=100) | 3 | 0.705 ± 0.021 | 0.676 ± 0.055 | 0.688 ± 0.020 | 0.684 ± 0.009 | 0.691 ± 0.033 | 0.687 ± 0.012 | 0.469 ± 0.009 | 0.482 ± 0.013 | 0.475 ± 0.008 | 594/782/548 |
| birnn_hatexplain b2_only (λ=100) | 3 | 0.758 ± 0.035 | 0.650 ± 0.057 | 0.698 ± 0.026 | 0.646 ± 0.008 | 0.705 ± 0.028 | 0.674 ± 0.014 | 0.484 ± 0.022 | 0.494 ± 0.055 | 0.488 ± 0.024 | 594/782/548 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 0.722 ± 0.019 | 0.672 ± 0.067 | 0.694 ± 0.032 | 0.655 ± 0.039 | 0.723 ± 0.064 | 0.685 ± 0.016 | 0.500 ± 0.032 | 0.455 ± 0.085 | 0.473 ± 0.040 | 594/782/548 |
| birnn_hatexplain as_run (λ=1) | 1 | 0.776 ± – | 0.648 ± – | 0.706 ± – | 0.614 ± – | 0.803 ± – | 0.696 ± – | 0.521 ± – | 0.385 ± – | 0.443 ± – | 594/782/548 |
| birnn_hatexplain proposed (λ=1) | 3 | 0.711 ± 0.027 | 0.731 ± 0.025 | 0.720 ± 0.006 | 0.680 ± 0.033 | 0.711 ± 0.058 | 0.693 ± 0.009 | 0.513 ± 0.016 | 0.459 ± 0.055 | 0.483 ± 0.025 | 594/782/548 |
| birnn_hatexplain as_run (λ=10) | 3 | 0.758 ± 0.054 | 0.663 ± 0.067 | 0.704 ± 0.013 | 0.651 ± 0.011 | 0.760 ± 0.032 | 0.701 ± 0.007 | 0.516 ± 0.043 | 0.454 ± 0.053 | 0.480 ± 0.016 | 594/782/548 |
| birnn_hatexplain proposed (λ=10) | 1 | 0.812 ± – | 0.588 ± – | 0.682 ± – | 0.622 ± – | 0.811 ± – | 0.704 ± – | 0.476 ± – | 0.412 ± – | 0.442 ± – | 594/782/548 |
| bert_hatexplain_released (R0) | 1 | 0.752 ± – | 0.739 ± – | 0.745 ± – | 0.736 ± – | 0.714 ± – | 0.725 ± – | 0.515 ± – | 0.547 ± – | 0.531 ± – | 594/782/548 |
| bert | 3 | 0.743 ± 0.014 | 0.795 ± 0.008 | 0.768 ± 0.005 | 0.735 ± 0.033 | 0.775 ± 0.056 | 0.753 ± 0.010 | 0.573 ± 0.014 | 0.479 ± 0.075 | 0.519 ± 0.041 | 594/782/548 |
| bert_hatexplain as_run (λ=100) | 3 | 0.730 ± 0.015 | 0.820 ± 0.019 | 0.772 ± 0.007 | 0.782 ± 0.009 | 0.669 ± 0.012 | 0.721 ± 0.005 | 0.530 ± 0.012 | 0.567 ± 0.032 | 0.547 ± 0.009 | 594/782/548 |
| bert_hatexplain proposed (λ=100) | 3 | 0.744 ± 0.013 | 0.793 ± 0.032 | 0.767 ± 0.010 | 0.773 ± 0.007 | 0.687 ± 0.032 | 0.727 ± 0.015 | 0.520 ± 0.012 | 0.565 ± 0.011 | 0.542 ± 0.011 | 594/782/548 |
| bert_hatexplain as_run (λ=0.001) | 3 | 0.743 ± 0.015 | 0.790 ± 0.016 | 0.766 ± 0.008 | 0.759 ± 0.009 | 0.730 ± 0.042 | 0.744 ± 0.023 | 0.545 ± 0.023 | 0.536 ± 0.010 | 0.541 ± 0.008 | 594/782/548 |
| bert_hatexplain b1_only (λ=100) | 3 | 0.756 ± 0.009 | 0.790 ± 0.029 | 0.773 ± 0.010 | 0.771 ± 0.015 | 0.692 ± 0.020 | 0.729 ± 0.004 | 0.516 ± 0.006 | 0.566 ± 0.029 | 0.539 ± 0.010 | 594/782/548 |
| bert_hatexplain b2_only (λ=100) | 3 | 0.721 ± 0.014 | 0.790 ± 0.008 | 0.754 ± 0.010 | 0.768 ± 0.011 | 0.646 ± 0.014 | 0.702 ± 0.010 | 0.515 ± 0.009 | 0.578 ± 0.008 | 0.545 ± 0.008 | 594/782/548 |
| bert_hatexplain không giám sát (λ=0) | 3 | 0.751 ± 0.010 | 0.783 ± 0.023 | 0.767 ± 0.006 | 0.761 ± 0.013 | 0.724 ± 0.031 | 0.742 ± 0.016 | 0.537 ± 0.014 | 0.549 ± 0.021 | 0.542 ± 0.004 | 594/782/548 |
| bert_hatexplain as_run (λ=1) | 1 | 0.725 ± – | 0.820 ± – | 0.769 ± – | 0.776 ± – | 0.679 ± – | 0.724 ± – | 0.528 ± – | 0.547 ± – | 0.538 ± – | 594/782/548 |
| bert_hatexplain proposed (λ=1) | 1 | 0.771 ± – | 0.783 ± – | 0.777 ± – | 0.754 ± – | 0.756 ± – | 0.755 ± – | 0.542 ± – | 0.531 ± – | 0.536 ± – | 594/782/548 |
| bert_hatexplain as_run (λ=10) | 3 | 0.742 ± 0.034 | 0.807 ± 0.030 | 0.772 ± 0.007 | 0.772 ± 0.016 | 0.708 ± 0.034 | 0.738 ± 0.014 | 0.549 ± 0.010 | 0.561 ± 0.023 | 0.555 ± 0.015 | 594/782/548 |
| bert_hatexplain proposed (λ=10) | 3 | 0.753 ± 0.002 | 0.793 ± 0.018 | 0.772 ± 0.007 | 0.770 ± 0.010 | 0.709 ± 0.029 | 0.738 ± 0.012 | 0.532 ± 0.016 | 0.560 ± 0.024 | 0.545 ± 0.009 | 594/782/548 |

### 2 lớp

| Nhóm | seed | P non-toxic | R non-toxic | F1 non-toxic | P toxic | R toxic | F1 toxic | Số bài (non-toxic/toxic) |
|---|---|---|---|---|---|---|---|---|
| birnn_attn | 3 | 0.657 ± 0.021 | 0.639 ± 0.021 | 0.648 ± 0.003 | 0.757 ± 0.004 | 0.771 ± 0.028 | 0.764 ± 0.012 | 782/1142 |
| birnn_hatexplain as_run (λ=100) | 3 | 0.635 ± 0.018 | 0.822 ± 0.024 | 0.716 ± 0.006 | 0.848 ± 0.013 | 0.676 ± 0.034 | 0.752 ± 0.018 | 782/1142 |
| birnn_hatexplain proposed (λ=100) | 3 | 0.652 ± 0.035 | 0.731 ± 0.095 | 0.685 ± 0.024 | 0.802 ± 0.045 | 0.728 ± 0.077 | 0.760 ± 0.026 | 782/1142 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 0.655 ± 0.035 | 0.727 ± 0.064 | 0.687 ± 0.014 | 0.799 ± 0.024 | 0.734 ± 0.060 | 0.763 ± 0.021 | 782/1142 |
| bert | 3 | 0.729 ± 0.022 | 0.744 ± 0.051 | 0.735 ± 0.016 | 0.823 ± 0.022 | 0.810 ± 0.033 | 0.816 ± 0.007 | 782/1142 |
| bert_hatexplain as_run (λ=100) | 3 | 0.761 ± 0.014 | 0.716 ± 0.023 | 0.737 ± 0.009 | 0.813 ± 0.010 | 0.846 ± 0.016 | 0.829 ± 0.005 | 782/1142 |
| bert_hatexplain proposed (λ=100) | 3 | 0.737 ± 0.020 | 0.760 ± 0.027 | 0.748 ± 0.005 | 0.833 ± 0.012 | 0.814 ± 0.025 | 0.823 ± 0.008 | 782/1142 |
| bert_hatexplain as_run (λ=0.001) | 3 | 0.733 ± 0.008 | 0.776 ± 0.003 | 0.754 ± 0.005 | 0.840 ± 0.003 | 0.806 ± 0.008 | 0.823 ± 0.005 | 782/1142 |
| bert_hatexplain không giám sát (λ=0) | 3 | 0.729 ± 0.016 | 0.769 ± 0.040 | 0.748 ± 0.010 | 0.836 ± 0.020 | 0.804 ± 0.027 | 0.819 ± 0.005 | 782/1142 |
| bert_hatexplain as_run (λ=10) | 3 | 0.739 ± 0.007 | 0.767 ± 0.010 | 0.753 ± 0.008 | 0.836 ± 0.007 | 0.815 ± 0.005 | 0.825 ± 0.005 | 782/1142 |
| bert_hatexplain proposed (λ=10) | 3 | 0.749 ± 0.028 | 0.736 ± 0.049 | 0.741 ± 0.011 | 0.822 ± 0.021 | 0.829 ± 0.038 | 0.825 ± 0.009 | 782/1142 |
| birnn_hatexplain as_run (λ=10) | 3 | 0.655 ± 0.003 | 0.777 ± 0.028 | 0.710 ± 0.010 | 0.825 ± 0.015 | 0.719 ± 0.014 | 0.768 ± 0.001 | 782/1142 |
| birnn_hatexplain proposed (λ=1) | 3 | 0.650 ± 0.018 | 0.770 ± 0.030 | 0.704 ± 0.008 | 0.820 ± 0.014 | 0.715 ± 0.032 | 0.763 ± 0.014 | 782/1142 |

## 2. Các cặp nhầm nhiều nhất (HateXplain-test)

Ba ô ngoài đường chéo lớn nhất của ma trận nhầm lẫn trung bình: nhãn thật → nhãn đoán, số bài, và tỉ lệ trên số bài của nhãn thật.

| Nhóm | Lớp | seed | Thứ 1 | Thứ 2 | Thứ 3 |
|---|---|---|---|---|---|
| birnn_attn | 3 | 3 | offensive → normal: 236.0 (43.1%) | normal → offensive: 141.3 (18.1%) | hatespeech → normal: 117.0 (19.7%) |
| birnn_attn | 2 | 3 | non-toxic → toxic: 282.0 (36.1%) | toxic → non-toxic: 262.0 (22.9%) | – |
| birnn_hatexplain as_run (λ=100) | 3 | 3 | offensive → normal: 220.3 (40.2%) | normal → offensive: 135.0 (17.3%) | hatespeech → normal: 94.7 (15.9%) |
| birnn_hatexplain as_run (λ=100) | 2 | 3 | toxic → non-toxic: 370.3 (32.4%) | non-toxic → toxic: 139.0 (17.8%) | – |
| birnn_hatexplain proposed (λ=100) | 3 | 3 | normal → offensive: 231.7 (29.6%) | offensive → normal: 168.7 (30.8%) | hatespeech → offensive: 118.3 (19.9%) |
| birnn_hatexplain proposed (λ=100) | 2 | 3 | toxic → non-toxic: 310.7 (27.2%) | non-toxic → toxic: 210.7 (26.9%) | – |
| birnn_hatexplain b1_only (λ=100) | 3 | 3 | offensive → normal: 183.3 (33.5%) | normal → offensive: 173.0 (22.1%) | hatespeech → offensive: 125.7 (21.2%) |
| birnn_hatexplain b2_only (λ=100) | 3 | 3 | offensive → normal: 212.7 (38.8%) | normal → offensive: 171.0 (21.9%) | hatespeech → offensive: 118.7 (20.0%) |
| birnn_hatexplain không giám sát (λ=0) | 3 | 3 | offensive → normal: 206.0 (37.6%) | normal → offensive: 154.3 (19.7%) | hatespeech → offensive: 98.3 (16.6%) |
| birnn_hatexplain không giám sát (λ=0) | 2 | 3 | toxic → non-toxic: 304.0 (26.6%) | non-toxic → toxic: 213.3 (27.3%) | – |
| birnn_hatexplain as_run (λ=1) | 3 | 1 | offensive → normal: 274.0 (50.0%) | hatespeech → normal: 121.0 (20.4%) | normal → offensive: 106.0 (13.6%) |
| birnn_hatexplain proposed (λ=1) | 3 | 3 | offensive → normal: 194.0 (35.4%) | normal → offensive: 151.0 (19.3%) | offensive → hatespeech: 102.3 (18.7%) |
| birnn_hatexplain as_run (λ=10) | 3 | 3 | offensive → normal: 222.0 (40.5%) | normal → offensive: 134.7 (17.2%) | hatespeech → offensive: 104.0 (17.5%) |
| birnn_hatexplain proposed (λ=10) | 3 | 1 | offensive → normal: 272.0 (49.6%) | hatespeech → offensive: 132.0 (22.2%) | normal → offensive: 117.0 (15.0%) |
| bert_hatexplain_released (R0) | 3 | 1 | normal → offensive: 168.0 (21.5%) | offensive → normal: 159.0 (29.0%) | hatespeech → offensive: 114.0 (19.2%) |
| bert | 3 | 3 | offensive → normal: 173.7 (31.7%) | normal → offensive: 123.7 (15.8%) | offensive → hatespeech: 111.7 (20.4%) |
| bert | 2 | 3 | toxic → non-toxic: 217.3 (19.0%) | non-toxic → toxic: 200.3 (25.6%) | – |
| bert_hatexplain as_run (λ=100) | 3 | 3 | normal → offensive: 193.0 (24.7%) | offensive → normal: 123.0 (22.4%) | offensive → hatespeech: 114.3 (20.9%) |
| bert_hatexplain as_run (λ=100) | 2 | 3 | non-toxic → toxic: 222.3 (28.4%) | toxic → non-toxic: 176.3 (15.4%) | – |
| bert_hatexplain proposed (λ=100) | 3 | 3 | normal → offensive: 187.7 (24.0%) | offensive → normal: 133.0 (24.3%) | offensive → hatespeech: 105.3 (19.2%) |
| bert_hatexplain proposed (λ=100) | 2 | 3 | toxic → non-toxic: 212.7 (18.6%) | non-toxic → toxic: 187.3 (24.0%) | – |
| bert_hatexplain as_run (λ=0.001) | 3 | 3 | normal → offensive: 156.7 (20.0%) | offensive → normal: 146.0 (26.6%) | offensive → hatespeech: 108.0 (19.7%) |
| bert_hatexplain as_run (λ=0.001) | 2 | 3 | toxic → non-toxic: 221.0 (19.4%) | non-toxic → toxic: 175.0 (22.4%) | – |
| bert_hatexplain b1_only (λ=100) | 3 | 3 | normal → offensive: 189.7 (24.3%) | offensive → normal: 137.7 (25.1%) | hatespeech → offensive: 101.3 (17.1%) |
| bert_hatexplain b2_only (λ=100) | 3 | 3 | normal → offensive: 199.7 (25.5%) | offensive → normal: 126.7 (23.1%) | offensive → hatespeech: 104.7 (19.1%) |
| bert_hatexplain không giám sát (λ=0) | 3 | 3 | normal → offensive: 166.7 (21.3%) | offensive → normal: 142.0 (25.9%) | offensive → hatespeech: 105.3 (19.2%) |
| bert_hatexplain không giám sát (λ=0) | 2 | 3 | toxic → non-toxic: 224.0 (19.6%) | non-toxic → toxic: 180.7 (23.1%) | – |
| bert_hatexplain as_run (λ=1) | 3 | 1 | normal → offensive: 185.0 (23.7%) | offensive → normal: 129.0 (23.5%) | offensive → hatespeech: 119.0 (21.7%) |
| bert_hatexplain proposed (λ=1) | 3 | 1 | offensive → normal: 162.0 (29.6%) | normal → offensive: 148.0 (18.9%) | hatespeech → offensive: 98.0 (16.5%) |
| bert_hatexplain as_run (λ=10) | 3 | 3 | normal → offensive: 166.7 (21.3%) | offensive → normal: 134.7 (24.6%) | offensive → hatespeech: 106.0 (19.3%) |
| bert_hatexplain proposed (λ=10) | 3 | 3 | normal → offensive: 174.3 (22.3%) | offensive → normal: 139.7 (25.5%) | offensive → hatespeech: 101.3 (18.5%) |
| bert_hatexplain as_run (λ=10) | 2 | 3 | toxic → non-toxic: 211.7 (18.5%) | non-toxic → toxic: 182.0 (23.3%) | – |
| bert_hatexplain proposed (λ=10) | 2 | 3 | non-toxic → toxic: 206.3 (26.4%) | toxic → non-toxic: 195.3 (17.1%) | – |
| birnn_hatexplain as_run (λ=10) | 2 | 3 | toxic → non-toxic: 320.7 (28.1%) | non-toxic → toxic: 174.3 (22.3%) | – |
| birnn_hatexplain proposed (λ=1) | 2 | 3 | toxic → non-toxic: 325.7 (28.5%) | non-toxic → toxic: 180.0 (23.0%) | – |

## 3. Ma trận nhầm lẫn (HateXplain-test, trung bình qua seed)

### 3 lớp

| Nhóm | seed | hatespeech → hatespeech | hatespeech → normal | hatespeech → offensive | normal → hatespeech | normal → normal | normal → offensive | offensive → hatespeech | offensive → normal | offensive → offensive |
|---|---|---|---|---|---|---|---|---|---|---|
| birnn_attn | 3 | 383.0 | 117.0 | 94.0 | 78.3 | 562.3 | 141.3 | 77.3 | 236.0 | 234.7 |
| birnn_hatexplain as_run (λ=100) | 3 | 411.0 | 94.7 | 88.3 | 62.3 | 584.7 | 135.0 | 91.7 | 220.3 | 236.0 |
| birnn_hatexplain proposed (λ=100) | 3 | 412.7 | 63.0 | 118.3 | 73.0 | 477.3 | 231.7 | 108.7 | 168.7 | 270.7 |
| birnn_hatexplain b1_only (λ=100) | 3 | 401.3 | 67.0 | 125.7 | 68.7 | 540.3 | 173.0 | 100.7 | 183.3 | 264.0 |
| birnn_hatexplain b2_only (λ=100) | 3 | 386.0 | 89.3 | 118.7 | 60.0 | 551.0 | 171.0 | 64.7 | 212.7 | 270.7 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 399.3 | 96.3 | 98.3 | 62.3 | 565.3 | 154.3 | 92.7 | 206.0 | 249.3 |
| birnn_hatexplain as_run (λ=1) | 1 | 385.0 | 121.0 | 88.0 | 48.0 | 628.0 | 106.0 | 63.0 | 274.0 | 211.0 |
| birnn_hatexplain proposed (λ=1) | 3 | 434.0 | 70.7 | 89.3 | 75.3 | 555.7 | 151.0 | 102.3 | 194.0 | 251.7 |
| birnn_hatexplain as_run (λ=10) | 3 | 393.7 | 96.3 | 104.0 | 53.3 | 594.0 | 134.7 | 77.0 | 222.0 | 249.0 |
| birnn_hatexplain proposed (λ=10) | 1 | 349.0 | 113.0 | 132.0 | 31.0 | 634.0 | 117.0 | 50.0 | 272.0 | 226.0 |
| bert_hatexplain_released (R0) | 1 | 439.0 | 41.0 | 114.0 | 56.0 | 558.0 | 168.0 | 89.0 | 159.0 | 300.0 |
| bert | 3 | 472.3 | 48.3 | 73.3 | 52.0 | 606.3 | 123.7 | 111.7 | 173.7 | 262.7 |
| bert_hatexplain as_run (λ=100) | 3 | 487.0 | 23.3 | 83.7 | 66.0 | 523.0 | 193.0 | 114.3 | 123.0 | 310.7 |
| bert_hatexplain proposed (λ=100) | 3 | 471.0 | 25.0 | 98.0 | 57.3 | 537.0 | 187.7 | 105.3 | 133.0 | 309.7 |
| bert_hatexplain as_run (λ=0.001) | 3 | 469.3 | 35.3 | 89.3 | 54.7 | 570.7 | 156.7 | 108.0 | 146.0 | 294.0 |
| bert_hatexplain b1_only (λ=100) | 3 | 469.3 | 23.3 | 101.3 | 51.0 | 541.3 | 189.7 | 100.3 | 137.7 | 310.0 |
| bert_hatexplain b2_only (λ=100) | 3 | 469.0 | 26.3 | 98.7 | 77.0 | 505.3 | 199.7 | 104.7 | 126.7 | 316.7 |
| bert_hatexplain không giám sát (λ=0) | 3 | 465.3 | 35.7 | 93.0 | 49.0 | 566.3 | 166.7 | 105.3 | 142.0 | 300.7 |
| bert_hatexplain as_run (λ=1) | 1 | 487.0 | 24.0 | 83.0 | 66.0 | 531.0 | 185.0 | 119.0 | 129.0 | 300.0 |
| bert_hatexplain proposed (λ=1) | 1 | 465.0 | 31.0 | 98.0 | 43.0 | 591.0 | 148.0 | 95.0 | 162.0 | 291.0 |
| bert_hatexplain as_run (λ=10) | 3 | 479.3 | 29.0 | 85.7 | 62.0 | 553.3 | 166.7 | 106.0 | 134.7 | 307.3 |
| bert_hatexplain proposed (λ=10) | 3 | 471.0 | 26.3 | 96.7 | 53.3 | 554.3 | 174.3 | 101.3 | 139.7 | 307.0 |

### 2 lớp

| Nhóm | seed | non-toxic → non-toxic | non-toxic → toxic | toxic → non-toxic | toxic → toxic |
|---|---|---|---|---|---|
| birnn_attn | 3 | 500.0 | 282.0 | 262.0 | 880.0 |
| birnn_hatexplain as_run (λ=100) | 3 | 643.0 | 139.0 | 370.3 | 771.7 |
| birnn_hatexplain proposed (λ=100) | 3 | 571.3 | 210.7 | 310.7 | 831.3 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 568.7 | 213.3 | 304.0 | 838.0 |
| bert | 3 | 581.7 | 200.3 | 217.3 | 924.7 |
| bert_hatexplain as_run (λ=100) | 3 | 559.7 | 222.3 | 176.3 | 965.7 |
| bert_hatexplain proposed (λ=100) | 3 | 594.7 | 187.3 | 212.7 | 929.3 |
| bert_hatexplain as_run (λ=0.001) | 3 | 607.0 | 175.0 | 221.0 | 921.0 |
| bert_hatexplain không giám sát (λ=0) | 3 | 601.3 | 180.7 | 224.0 | 918.0 |
| bert_hatexplain as_run (λ=10) | 3 | 600.0 | 182.0 | 211.7 | 930.3 |
| bert_hatexplain proposed (λ=10) | 3 | 575.7 | 206.3 | 195.3 | 946.7 |
| birnn_hatexplain as_run (λ=10) | 3 | 607.7 | 174.3 | 320.7 | 821.3 |
| birnn_hatexplain proposed (λ=1) | 3 | 602.0 | 180.0 | 325.7 | 816.3 |

## 4. Davidson-test

Đánh giá chéo (`davidson_eval.json`): mô hình 3 lớp chấm 3 lớp, mô hình 2 lớp chấm nhị phân; mốc trong miền là mô hình huấn luyện trên Davidson. **not directly equivalent**: hai dataset khác nhau về định nghĩa nhãn, nền tảng, thời gian và cách lấy mẫu.

### P/R/F1 từng lớp

#### 3 lớp

| Nhóm | seed | P hatespeech | R hatespeech | F1 hatespeech | P normal | R normal | F1 normal | P offensive | R offensive | F1 offensive | Số bài (hatespeech/normal/offensive) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birnn_attn | 3 | 0.274 ± 0.021 | 0.130 ± 0.038 | 0.174 ± 0.031 | 0.243 ± 0.009 | 0.833 ± 0.005 | 0.376 ± 0.010 | 0.891 ± 0.001 | 0.456 ± 0.033 | 0.603 ± 0.029 | 138/416/1921 |
| birnn_hatexplain as_run (λ=100) | 3 | 0.357 ± 0.051 | 0.147 ± 0.011 | 0.207 ± 0.004 | 0.223 ± 0.010 | 0.893 ± 0.039 | 0.357 ± 0.012 | 0.876 ± 0.002 | 0.341 ± 0.048 | 0.490 ± 0.049 | 138/416/1921 |
| birnn_hatexplain proposed (λ=100) | 3 | 0.334 ± 0.088 | 0.198 ± 0.055 | 0.239 ± 0.019 | 0.265 ± 0.012 | 0.820 ± 0.116 | 0.399 ± 0.007 | 0.882 ± 0.028 | 0.501 ± 0.086 | 0.635 ± 0.062 | 138/416/1921 |
| birnn_hatexplain b1_only (λ=100) | 3 | 0.261 ± 0.088 | 0.143 ± 0.018 | 0.179 ± 0.009 | 0.216 ± 0.015 | 0.815 ± 0.031 | 0.342 ± 0.017 | 0.858 ± 0.014 | 0.366 ± 0.070 | 0.511 ± 0.073 | 138/416/1921 |
| birnn_hatexplain b2_only (λ=100) | 3 | 0.412 ± 0.098 | 0.150 ± 0.011 | 0.217 ± 0.004 | 0.263 ± 0.041 | 0.892 ± 0.050 | 0.405 ± 0.053 | 0.901 ± 0.024 | 0.468 ± 0.090 | 0.613 ± 0.081 | 138/416/1921 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 0.244 ± 0.017 | 0.138 ± 0.043 | 0.174 ± 0.040 | 0.230 ± 0.030 | 0.785 ± 0.096 | 0.353 ± 0.023 | 0.866 ± 0.009 | 0.427 ± 0.146 | 0.562 ± 0.124 | 138/416/1921 |
| birnn_hatexplain as_run (λ=1) | 1 | 0.275 ± – | 0.101 ± – | 0.148 ± – | 0.209 ± – | 0.916 ± – | 0.341 ± – | 0.877 ± – | 0.276 ± – | 0.420 ± – | 138/416/1921 |
| birnn_hatexplain proposed (λ=1) | 3 | 0.303 ± 0.026 | 0.169 ± 0.025 | 0.217 ± 0.027 | 0.224 ± 0.025 | 0.859 ± 0.030 | 0.354 ± 0.029 | 0.868 ± 0.017 | 0.355 ± 0.117 | 0.497 ± 0.127 | 138/416/1921 |
| birnn_hatexplain as_run (λ=10) | 3 | 0.299 ± 0.039 | 0.123 ± 0.033 | 0.171 ± 0.031 | 0.227 ± 0.023 | 0.861 ± 0.042 | 0.358 ± 0.025 | 0.876 ± 0.007 | 0.375 ± 0.104 | 0.520 ± 0.099 | 138/416/1921 |
| birnn_hatexplain proposed (λ=10) | 1 | 0.486 ± – | 0.123 ± – | 0.197 ± – | 0.210 ± – | 0.947 ± – | 0.343 ± – | 0.870 ± – | 0.254 ± – | 0.393 ± – | 138/416/1921 |
| bert_hatexplain_released (R0) | 1 | 0.351 ± – | 0.145 ± – | 0.205 ± – | 0.344 ± – | 0.877 ± – | 0.494 ± – | 0.912 ± – | 0.643 ± – | 0.754 ± – | 138/416/1921 |
| bert | 3 | 0.411 ± 0.042 | 0.205 ± 0.004 | 0.274 ± 0.013 | 0.282 ± 0.050 | 0.870 ± 0.056 | 0.423 ± 0.051 | 0.900 ± 0.016 | 0.511 ± 0.119 | 0.646 ± 0.092 | 138/416/1921 |
| bert_hatexplain as_run (λ=100) | 3 | 0.481 ± 0.070 | 0.227 ± 0.017 | 0.306 ± 0.001 | 0.329 ± 0.010 | 0.906 ± 0.008 | 0.483 ± 0.011 | 0.912 ± 0.009 | 0.599 ± 0.020 | 0.723 ± 0.016 | 138/416/1921 |
| bert_hatexplain proposed (λ=100) | 3 | 0.495 ± 0.021 | 0.210 ± 0.040 | 0.293 ± 0.039 | 0.322 ± 0.023 | 0.911 ± 0.006 | 0.476 ± 0.025 | 0.910 ± 0.006 | 0.586 ± 0.044 | 0.712 ± 0.035 | 138/416/1921 |
| bert_hatexplain as_run (λ=0.001) | 3 | 0.409 ± 0.025 | 0.181 ± 0.022 | 0.251 ± 0.025 | 0.308 ± 0.031 | 0.847 ± 0.041 | 0.450 ± 0.029 | 0.898 ± 0.009 | 0.588 ± 0.075 | 0.709 ± 0.055 | 138/416/1921 |
| bert_hatexplain b1_only (λ=100) | 3 | 0.512 ± 0.014 | 0.210 ± 0.007 | 0.298 ± 0.005 | 0.320 ± 0.046 | 0.898 ± 0.012 | 0.470 ± 0.050 | 0.901 ± 0.010 | 0.579 ± 0.088 | 0.702 ± 0.069 | 138/416/1921 |
| bert_hatexplain b2_only (λ=100) | 3 | 0.438 ± 0.021 | 0.184 ± 0.029 | 0.258 ± 0.033 | 0.402 ± 0.032 | 0.905 ± 0.011 | 0.556 ± 0.029 | 0.922 ± 0.003 | 0.709 ± 0.039 | 0.801 ± 0.024 | 138/416/1921 |
| bert_hatexplain không giám sát (λ=0) | 3 | 0.388 ± 0.007 | 0.174 ± 0.022 | 0.239 ± 0.020 | 0.313 ± 0.037 | 0.855 ± 0.030 | 0.457 ± 0.038 | 0.900 ± 0.008 | 0.592 ± 0.085 | 0.712 ± 0.065 | 138/416/1921 |
| bert_hatexplain as_run (λ=1) | 1 | 0.413 ± – | 0.188 ± – | 0.259 ± – | 0.291 ± – | 0.851 ± – | 0.434 ± – | 0.895 ± – | 0.557 ± – | 0.687 ± – | 138/416/1921 |
| bert_hatexplain proposed (λ=1) | 1 | 0.600 ± – | 0.152 ± – | 0.243 ± – | 0.269 ± – | 0.923 ± – | 0.417 ± – | 0.896 ± – | 0.473 ± – | 0.619 ± – | 138/416/1921 |
| bert_hatexplain as_run (λ=10) | 3 | 0.427 ± 0.052 | 0.176 ± 0.042 | 0.245 ± 0.031 | 0.335 ± 0.047 | 0.901 ± 0.010 | 0.487 ± 0.049 | 0.910 ± 0.011 | 0.608 ± 0.081 | 0.727 ± 0.063 | 138/416/1921 |
| bert_hatexplain proposed (λ=10) | 3 | 0.521 ± 0.011 | 0.210 ± 0.019 | 0.299 ± 0.020 | 0.311 ± 0.021 | 0.912 ± 0.014 | 0.464 ± 0.023 | 0.909 ± 0.002 | 0.566 ± 0.047 | 0.697 ± 0.036 | 138/416/1921 |
| birnn_attn, trên Davidson (trong miền) | 3 | 0.324 ± 0.045 | 0.367 ± 0.068 | 0.340 ± 0.033 | 0.684 ± 0.052 | 0.958 ± 0.018 | 0.797 ± 0.031 | 0.965 ± 0.003 | 0.869 ± 0.009 | 0.914 ± 0.004 | 138/416/1921 |
| bert, trên Davidson (trong miền) | 3 | 0.481 ± 0.039 | 0.365 ± 0.048 | 0.413 ± 0.030 | 0.883 ± 0.027 | 0.906 ± 0.032 | 0.894 ± 0.008 | 0.943 ± 0.006 | 0.954 ± 0.011 | 0.949 ± 0.003 | 138/416/1921 |

#### 2 lớp

| Nhóm | seed | P non-toxic | R non-toxic | F1 non-toxic | P toxic | R toxic | F1 toxic | Số bài (non-toxic/toxic) |
|---|---|---|---|---|---|---|---|---|
| birnn_attn | 3 | 0.192 ± 0.011 | 0.704 ± 0.080 | 0.302 ± 0.020 | 0.872 ± 0.022 | 0.402 ± 0.033 | 0.550 ± 0.028 | 416/2059 |
| birnn_hatexplain as_run (λ=100) | 3 | 0.192 ± 0.003 | 0.912 ± 0.013 | 0.317 ± 0.003 | 0.927 ± 0.003 | 0.225 ± 0.025 | 0.362 ± 0.031 | 416/2059 |
| birnn_hatexplain proposed (λ=100) | 3 | 0.230 ± 0.017 | 0.895 ± 0.019 | 0.365 ± 0.021 | 0.948 ± 0.007 | 0.390 ± 0.067 | 0.550 ± 0.066 | 416/2059 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 0.210 ± 0.011 | 0.797 ± 0.048 | 0.332 ± 0.012 | 0.906 ± 0.012 | 0.392 ± 0.067 | 0.545 ± 0.063 | 416/2059 |
| bert | 3 | 0.246 ± 0.040 | 0.845 ± 0.042 | 0.379 ± 0.042 | 0.936 ± 0.002 | 0.461 ± 0.134 | 0.610 ± 0.119 | 416/2059 |
| bert_hatexplain as_run (λ=100) | 3 | 0.297 ± 0.031 | 0.919 ± 0.007 | 0.449 ± 0.036 | 0.971 ± 0.003 | 0.556 ± 0.072 | 0.706 ± 0.060 | 416/2059 |
| bert_hatexplain proposed (λ=100) | 3 | 0.271 ± 0.035 | 0.930 ± 0.015 | 0.419 ± 0.040 | 0.972 ± 0.001 | 0.486 ± 0.093 | 0.645 ± 0.080 | 416/2059 |
| bert_hatexplain as_run (λ=0.001) | 3 | 0.243 ± 0.028 | 0.887 ± 0.004 | 0.381 ± 0.034 | 0.949 ± 0.009 | 0.437 ± 0.079 | 0.596 ± 0.075 | 416/2059 |
| bert_hatexplain không giám sát (λ=0) | 3 | 0.246 ± 0.032 | 0.882 ± 0.010 | 0.384 ± 0.037 | 0.948 ± 0.006 | 0.445 ± 0.097 | 0.602 ± 0.089 | 416/2059 |
| bert_hatexplain as_run (λ=10) | 3 | 0.252 ± 0.030 | 0.918 ± 0.004 | 0.395 ± 0.037 | 0.963 ± 0.007 | 0.443 ± 0.091 | 0.603 ± 0.089 | 416/2059 |
| bert_hatexplain proposed (λ=10) | 3 | 0.287 ± 0.046 | 0.923 ± 0.023 | 0.436 ± 0.052 | 0.971 ± 0.002 | 0.521 ± 0.130 | 0.672 ± 0.116 | 416/2059 |
| birnn_hatexplain as_run (λ=10) | 3 | 0.193 ± 0.003 | 0.853 ± 0.018 | 0.315 ± 0.006 | 0.904 ± 0.011 | 0.280 ± 0.001 | 0.427 ± 0.002 | 416/2059 |
| birnn_hatexplain proposed (λ=1) | 3 | 0.198 ± 0.015 | 0.869 ± 0.025 | 0.323 ± 0.018 | 0.914 ± 0.013 | 0.286 ± 0.080 | 0.432 ± 0.091 | 416/2059 |

### Các cặp nhầm nhiều nhất

| Nhóm | Lớp | seed | Thứ 1 | Thứ 2 | Thứ 3 |
|---|---|---|---|---|---|
| birnn_attn | 3 | 3 | offensive → normal: 1010.7 (52.6%) | hatespeech → normal: 68.0 (49.3%) | normal → offensive: 55.3 (13.3%) |
| birnn_attn | 2 | 3 | toxic → non-toxic: 1230.7 (59.8%) | non-toxic → toxic: 123.0 (29.6%) | – |
| birnn_hatexplain as_run (λ=100) | 3 | 3 | offensive → normal: 1234.3 (64.3%) | hatespeech → normal: 62.7 (45.4%) | hatespeech → offensive: 55.0 (39.9%) |
| birnn_hatexplain as_run (λ=100) | 2 | 3 | toxic → non-toxic: 1595.3 (77.5%) | non-toxic → toxic: 36.7 (8.8%) | – |
| birnn_hatexplain proposed (λ=100) | 3 | 3 | offensive → normal: 904.7 (47.1%) | normal → offensive: 67.7 (16.3%) | hatespeech → offensive: 65.3 (47.3%) |
| birnn_hatexplain proposed (λ=100) | 2 | 3 | toxic → non-toxic: 1256.3 (61.0%) | non-toxic → toxic: 43.7 (10.5%) | – |
| birnn_hatexplain b1_only (λ=100) | 3 | 3 | offensive → normal: 1172.0 (61.0%) | hatespeech → normal: 63.0 (45.7%) | normal → offensive: 59.7 (14.3%) |
| birnn_hatexplain b2_only (λ=100) | 3 | 3 | offensive → normal: 1001.0 (52.1%) | hatespeech → offensive: 62.0 (44.9%) | hatespeech → normal: 55.3 (40.1%) |
| birnn_hatexplain không giám sát (λ=0) | 3 | 3 | offensive → normal: 1057.0 (55.0%) | normal → offensive: 75.0 (18.0%) | hatespeech → normal: 65.7 (47.6%) |
| birnn_hatexplain không giám sát (λ=0) | 2 | 3 | toxic → non-toxic: 1252.7 (60.8%) | non-toxic → toxic: 84.3 (20.3%) | – |
| birnn_hatexplain as_run (λ=1) | 3 | 1 | offensive → normal: 1359.0 (70.7%) | hatespeech → normal: 80.0 (58.0%) | hatespeech → offensive: 44.0 (31.9%) |
| birnn_hatexplain proposed (λ=1) | 3 | 3 | offensive → normal: 1195.7 (62.2%) | hatespeech → normal: 64.0 (46.4%) | hatespeech → offensive: 50.7 (36.7%) |
| birnn_hatexplain as_run (λ=10) | 3 | 3 | offensive → normal: 1172.0 (61.0%) | hatespeech → normal: 65.7 (47.6%) | hatespeech → offensive: 55.3 (40.1%) |
| birnn_hatexplain proposed (λ=10) | 3 | 1 | offensive → normal: 1416.0 (73.7%) | hatespeech → normal: 70.0 (50.7%) | hatespeech → offensive: 51.0 (37.0%) |
| bert_hatexplain_released (R0) | 3 | 1 | offensive → normal: 656.0 (34.1%) | hatespeech → offensive: 77.0 (55.8%) | normal → offensive: 43.0 (10.3%) |
| bert | 3 | 3 | offensive → normal: 907.7 (47.2%) | hatespeech → offensive: 65.3 (47.3%) | normal → offensive: 45.0 (10.8%) |
| bert | 2 | 3 | toxic → non-toxic: 1110.7 (53.9%) | non-toxic → toxic: 64.7 (15.5%) | – |
| bert_hatexplain as_run (λ=100) | 3 | 3 | offensive → normal: 740.7 (38.6%) | hatespeech → offensive: 78.7 (57.0%) | normal → offensive: 32.7 (7.9%) |
| bert_hatexplain as_run (λ=100) | 2 | 3 | toxic → non-toxic: 913.7 (44.4%) | non-toxic → toxic: 33.7 (8.1%) | – |
| bert_hatexplain proposed (λ=100) | 3 | 3 | offensive → normal: 772.3 (40.2%) | hatespeech → offensive: 80.3 (58.2%) | normal → offensive: 31.0 (7.5%) |
| bert_hatexplain proposed (λ=100) | 2 | 3 | toxic → non-toxic: 1058.0 (51.4%) | non-toxic → toxic: 29.0 (7.0%) | – |
| bert_hatexplain as_run (λ=0.001) | 3 | 3 | offensive → normal: 763.0 (39.7%) | hatespeech → offensive: 72.7 (52.7%) | normal → offensive: 56.0 (13.5%) |
| bert_hatexplain as_run (λ=0.001) | 2 | 3 | toxic → non-toxic: 1160.0 (56.3%) | non-toxic → toxic: 47.0 (11.3%) | – |
| bert_hatexplain b1_only (λ=100) | 3 | 3 | offensive → normal: 787.0 (41.0%) | hatespeech → offensive: 84.0 (60.9%) | normal → offensive: 37.0 (8.9%) |
| bert_hatexplain b2_only (λ=100) | 3 | 3 | offensive → normal: 534.7 (27.8%) | hatespeech → offensive: 83.3 (60.4%) | normal → offensive: 32.0 (7.7%) |
| bert_hatexplain không giám sát (λ=0) | 3 | 3 | offensive → normal: 753.7 (39.2%) | hatespeech → offensive: 73.7 (53.4%) | normal → offensive: 52.3 (12.6%) |
| bert_hatexplain không giám sát (λ=0) | 2 | 3 | toxic → non-toxic: 1143.0 (55.5%) | non-toxic → toxic: 49.0 (11.8%) | – |
| bert_hatexplain as_run (λ=1) | 3 | 1 | offensive → normal: 823.0 (42.8%) | hatespeech → offensive: 73.0 (52.9%) | normal → offensive: 53.0 (12.7%) |
| bert_hatexplain proposed (λ=1) | 3 | 1 | offensive → normal: 1000.0 (52.1%) | hatespeech → offensive: 75.0 (54.3%) | hatespeech → normal: 42.0 (30.4%) |
| bert_hatexplain as_run (λ=10) | 3 | 3 | offensive → normal: 724.3 (37.7%) | hatespeech → offensive: 78.0 (56.5%) | hatespeech → normal: 35.7 (25.8%) |
| bert_hatexplain proposed (λ=10) | 3 | 3 | offensive → normal: 812.7 (42.3%) | hatespeech → offensive: 78.7 (57.0%) | normal → offensive: 30.7 (7.4%) |
| birnn_attn, trên Davidson (trong miền) | 3 | 3 | offensive → normal: 151.0 (7.9%) | offensive → hatespeech: 100.7 (5.2%) | hatespeech → offensive: 51.7 (37.4%) |
| bert, trên Davidson (trong miền) | 3 | 3 | hatespeech → offensive: 78.3 (56.8%) | offensive → hatespeech: 47.7 (2.5%) | offensive → normal: 41.0 (2.1%) |
| bert_hatexplain as_run (λ=10) | 2 | 3 | toxic → non-toxic: 1147.3 (55.7%) | non-toxic → toxic: 34.0 (8.2%) | – |
| bert_hatexplain proposed (λ=10) | 2 | 3 | toxic → non-toxic: 985.3 (47.9%) | non-toxic → toxic: 32.0 (7.7%) | – |
| birnn_hatexplain as_run (λ=10) | 2 | 3 | toxic → non-toxic: 1482.7 (72.0%) | non-toxic → toxic: 61.3 (14.7%) | – |
| birnn_hatexplain proposed (λ=1) | 2 | 3 | toxic → non-toxic: 1469.7 (71.4%) | non-toxic → toxic: 54.7 (13.1%) | – |

### Ma trận nhầm lẫn (trung bình qua seed)

#### 3 lớp

| Nhóm | seed | hatespeech → hatespeech | hatespeech → normal | hatespeech → offensive | normal → hatespeech | normal → normal | normal → offensive | offensive → hatespeech | offensive → normal | offensive → offensive |
|---|---|---|---|---|---|---|---|---|---|---|
| birnn_attn | 3 | 18.0 | 68.0 | 52.0 | 14.3 | 346.3 | 55.3 | 34.3 | 1010.7 | 876.0 |
| birnn_hatexplain as_run (λ=100) | 3 | 20.3 | 62.7 | 55.0 | 7.0 | 371.3 | 37.7 | 31.0 | 1234.3 | 655.7 |
| birnn_hatexplain proposed (λ=100) | 3 | 27.3 | 45.3 | 65.3 | 7.3 | 341.0 | 67.7 | 54.3 | 904.7 | 962.0 |
| birnn_hatexplain b1_only (λ=100) | 3 | 19.7 | 63.0 | 55.3 | 17.3 | 339.0 | 59.7 | 45.3 | 1172.0 | 703.7 |
| birnn_hatexplain b2_only (λ=100) | 3 | 20.7 | 55.3 | 62.0 | 10.3 | 371.0 | 34.7 | 21.7 | 1001.0 | 898.3 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 19.0 | 65.7 | 53.3 | 14.3 | 326.7 | 75.0 | 43.7 | 1057.0 | 820.3 |
| birnn_hatexplain as_run (λ=1) | 1 | 14.0 | 80.0 | 44.0 | 5.0 | 381.0 | 30.0 | 32.0 | 1359.0 | 530.0 |
| birnn_hatexplain proposed (λ=1) | 3 | 23.3 | 64.0 | 50.7 | 9.3 | 357.3 | 49.3 | 44.0 | 1195.7 | 681.3 |
| birnn_hatexplain as_run (λ=10) | 3 | 17.0 | 65.7 | 55.3 | 12.0 | 358.3 | 45.7 | 29.3 | 1172.0 | 719.7 |
| birnn_hatexplain proposed (λ=10) | 1 | 17.0 | 70.0 | 51.0 | 0.0 | 394.0 | 22.0 | 18.0 | 1416.0 | 487.0 |
| bert_hatexplain_released (R0) | 1 | 20.0 | 41.0 | 77.0 | 8.0 | 365.0 | 43.0 | 29.0 | 656.0 | 1236.0 |
| bert | 3 | 28.3 | 44.3 | 65.3 | 9.0 | 362.0 | 45.0 | 32.0 | 907.7 | 981.3 |
| bert_hatexplain as_run (λ=100) | 3 | 31.3 | 28.0 | 78.7 | 6.3 | 377.0 | 32.7 | 29.0 | 740.7 | 1151.3 |
| bert_hatexplain proposed (λ=100) | 3 | 29.0 | 28.7 | 80.3 | 6.0 | 379.0 | 31.0 | 23.7 | 772.3 | 1125.0 |
| bert_hatexplain as_run (λ=0.001) | 3 | 25.0 | 40.3 | 72.7 | 7.7 | 352.3 | 56.0 | 28.3 | 763.0 | 1129.7 |
| bert_hatexplain b1_only (λ=100) | 3 | 29.0 | 25.0 | 84.0 | 5.3 | 373.7 | 37.0 | 22.3 | 787.0 | 1111.7 |
| bert_hatexplain b2_only (λ=100) | 3 | 25.3 | 29.3 | 83.3 | 7.7 | 376.3 | 32.0 | 24.7 | 534.7 | 1361.7 |
| bert_hatexplain không giám sát (λ=0) | 3 | 24.0 | 40.3 | 73.7 | 8.0 | 355.7 | 52.3 | 30.0 | 753.7 | 1137.3 |
| bert_hatexplain as_run (λ=1) | 1 | 26.0 | 39.0 | 73.0 | 9.0 | 354.0 | 53.0 | 28.0 | 823.0 | 1070.0 |
| bert_hatexplain proposed (λ=1) | 1 | 21.0 | 42.0 | 75.0 | 2.0 | 384.0 | 30.0 | 12.0 | 1000.0 | 909.0 |
| bert_hatexplain as_run (λ=10) | 3 | 24.3 | 35.7 | 78.0 | 5.3 | 375.0 | 35.7 | 29.0 | 724.3 | 1167.7 |
| bert_hatexplain proposed (λ=10) | 3 | 29.0 | 30.3 | 78.7 | 6.0 | 379.3 | 30.7 | 20.7 | 812.7 | 1087.7 |
| birnn_attn, trên Davidson (trong miền) | 3 | 50.7 | 35.7 | 51.7 | 8.3 | 398.7 | 9.0 | 100.7 | 151.0 | 1669.3 |
| bert, trên Davidson (trong miền) | 3 | 50.3 | 9.3 | 78.3 | 7.3 | 377.0 | 31.7 | 47.7 | 41.0 | 1832.3 |

#### 2 lớp

| Nhóm | seed | non-toxic → non-toxic | non-toxic → toxic | toxic → non-toxic | toxic → toxic |
|---|---|---|---|---|---|
| birnn_attn | 3 | 293.0 | 123.0 | 1230.7 | 828.3 |
| birnn_hatexplain as_run (λ=100) | 3 | 379.3 | 36.7 | 1595.3 | 463.7 |
| birnn_hatexplain proposed (λ=100) | 3 | 372.3 | 43.7 | 1256.3 | 802.7 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 331.7 | 84.3 | 1252.7 | 806.3 |
| bert | 3 | 351.3 | 64.7 | 1110.7 | 948.3 |
| bert_hatexplain as_run (λ=100) | 3 | 382.3 | 33.7 | 913.7 | 1145.3 |
| bert_hatexplain proposed (λ=100) | 3 | 387.0 | 29.0 | 1058.0 | 1001.0 |
| bert_hatexplain as_run (λ=0.001) | 3 | 369.0 | 47.0 | 1160.0 | 899.0 |
| bert_hatexplain không giám sát (λ=0) | 3 | 367.0 | 49.0 | 1143.0 | 916.0 |
| bert_hatexplain as_run (λ=10) | 3 | 382.0 | 34.0 | 1147.3 | 911.7 |
| bert_hatexplain proposed (λ=10) | 3 | 384.0 | 32.0 | 985.3 | 1073.7 |
| birnn_hatexplain as_run (λ=10) | 3 | 354.7 | 61.3 | 1482.7 | 576.3 |
| birnn_hatexplain proposed (λ=1) | 3 | 361.3 | 54.7 | 1469.7 | 589.3 |

## 5. AUC theo cộng đồng (HateXplain-test, mô hình 2 lớp)

AUC từ `bias_scores.json` của từng lượt (trung bình ± std qua seed). Subgroup: bài toxic so với bài non-toxic của cộng đồng; BPSN: bài non-toxic của cộng đồng so với bài toxic không thuộc cộng đồng; BNSP: bài toxic của cộng đồng so với bài non-toxic không thuộc cộng đồng (chỉ các bài có cộng đồng trong top 10). AUC của một cộng đồng có ít bài một loại thì kém ổn định.

Số bài test theo cộng đồng (nhãn 2 lớp theo đa số, như các lượt chấm). Cộng đồng có ít bài của một loại nhất là Hispanic: 33 bài toxic, 2 bài non-toxic.

| Số bài test | African | Islam | Jewish | Homosexual | Women | Refugee | Arab | Caucasian | Asian | Hispanic |
|---|---|---|---|---|---|---|---|---|---|---|
| toxic | 294 | 173 | 175 | 156 | 126 | 53 | 60 | 38 | 28 | 33 |
| non-toxic | 21 | 21 | 13 | 26 | 21 | 32 | 7 | 14 | 8 | 2 |

### Subgroup

| Nhóm | seed | African | Islam | Jewish | Homosexual | Women | Refugee | Arab | Caucasian | Asian | Hispanic |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birnn_attn | 3 | 0.693 ± 0.006 | 0.703 ± 0.060 | 0.774 ± 0.017 | 0.783 ± 0.006 | 0.713 ± 0.025 | 0.671 ± 0.029 | 0.644 ± 0.015 | 0.672 ± 0.039 | 0.647 ± 0.028 | 0.621 ± 0.172 |
| birnn_hatexplain as_run (λ=100) | 3 | 0.752 ± 0.011 | 0.774 ± 0.018 | 0.822 ± 0.028 | 0.824 ± 0.010 | 0.754 ± 0.010 | 0.699 ± 0.027 | 0.664 ± 0.074 | 0.766 ± 0.009 | 0.710 ± 0.020 | 0.611 ± 0.068 |
| birnn_hatexplain proposed (λ=100) | 3 | 0.734 ± 0.008 | 0.771 ± 0.005 | 0.797 ± 0.033 | 0.807 ± 0.025 | 0.720 ± 0.019 | 0.697 ± 0.007 | 0.580 ± 0.048 | 0.776 ± 0.021 | 0.783 ± 0.022 | 0.616 ± 0.091 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 0.699 ± 0.010 | 0.790 ± 0.018 | 0.782 ± 0.016 | 0.823 ± 0.030 | 0.822 ± 0.018 | 0.663 ± 0.037 | 0.605 ± 0.045 | 0.749 ± 0.027 | 0.598 ± 0.049 | 0.566 ± 0.076 |
| bert | 3 | 0.827 ± 0.016 | 0.875 ± 0.008 | 0.780 ± 0.048 | 0.865 ± 0.004 | 0.813 ± 0.023 | 0.815 ± 0.035 | 0.712 ± 0.031 | 0.788 ± 0.038 | 0.616 ± 0.066 | 0.707 ± 0.187 |
| bert_hatexplain as_run (λ=100) | 3 | 0.828 ± 0.004 | 0.874 ± 0.007 | 0.828 ± 0.019 | 0.880 ± 0.014 | 0.767 ± 0.018 | 0.828 ± 0.009 | 0.735 ± 0.022 | 0.845 ± 0.017 | 0.734 ± 0.036 | 0.778 ± 0.083 |
| bert_hatexplain proposed (λ=100) | 3 | 0.799 ± 0.007 | 0.872 ± 0.007 | 0.826 ± 0.012 | 0.880 ± 0.001 | 0.766 ± 0.017 | 0.790 ± 0.013 | 0.670 ± 0.043 | 0.832 ± 0.019 | 0.777 ± 0.044 | 0.667 ± 0.118 |
| bert_hatexplain as_run (λ=0.001) | 3 | 0.843 ± 0.009 | 0.872 ± 0.012 | 0.848 ± 0.026 | 0.879 ± 0.007 | 0.809 ± 0.025 | 0.795 ± 0.018 | 0.775 ± 0.043 | 0.801 ± 0.030 | 0.738 ± 0.062 | 0.702 ± 0.110 |
| bert_hatexplain không giám sát (λ=0) | 3 | 0.835 ± 0.004 | 0.871 ± 0.013 | 0.851 ± 0.021 | 0.870 ± 0.014 | 0.798 ± 0.025 | 0.802 ± 0.028 | 0.731 ± 0.019 | 0.789 ± 0.038 | 0.696 ± 0.054 | 0.783 ± 0.017 |
| bert_hatexplain as_run (λ=10) | 3 | 0.832 ± 0.006 | 0.861 ± 0.015 | 0.832 ± 0.014 | 0.883 ± 0.003 | 0.794 ± 0.017 | 0.809 ± 0.015 | 0.717 ± 0.049 | 0.826 ± 0.017 | 0.720 ± 0.055 | 0.798 ± 0.099 |
| bert_hatexplain proposed (λ=10) | 3 | 0.800 ± 0.007 | 0.868 ± 0.014 | 0.825 ± 0.013 | 0.882 ± 0.005 | 0.766 ± 0.019 | 0.793 ± 0.013 | 0.667 ± 0.042 | 0.847 ± 0.016 | 0.769 ± 0.046 | 0.662 ± 0.068 |
| birnn_hatexplain as_run (λ=10) | 3 | 0.773 ± 0.013 | 0.774 ± 0.030 | 0.809 ± 0.051 | 0.822 ± 0.005 | 0.795 ± 0.025 | 0.689 ± 0.007 | 0.688 ± 0.025 | 0.744 ± 0.016 | 0.665 ± 0.039 | 0.571 ± 0.057 |
| birnn_hatexplain proposed (λ=1) | 3 | 0.738 ± 0.006 | 0.778 ± 0.019 | 0.779 ± 0.065 | 0.837 ± 0.007 | 0.789 ± 0.010 | 0.699 ± 0.030 | 0.648 ± 0.049 | 0.741 ± 0.025 | 0.644 ± 0.019 | 0.591 ± 0.052 |

### BPSN

| Nhóm | seed | African | Islam | Jewish | Homosexual | Women | Refugee | Arab | Caucasian | Asian | Hispanic |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birnn_attn | 3 | 0.591 ± 0.018 | 0.734 ± 0.034 | 0.511 ± 0.011 | 0.807 ± 0.007 | 0.820 ± 0.015 | 0.840 ± 0.021 | 0.559 ± 0.021 | 0.876 ± 0.011 | 0.771 ± 0.015 | 0.579 ± 0.118 |
| birnn_hatexplain as_run (λ=100) | 3 | 0.607 ± 0.012 | 0.779 ± 0.019 | 0.611 ± 0.063 | 0.850 ± 0.006 | 0.840 ± 0.013 | 0.863 ± 0.012 | 0.587 ± 0.061 | 0.911 ± 0.010 | 0.808 ± 0.046 | 0.459 ± 0.052 |
| birnn_hatexplain proposed (λ=100) | 3 | 0.605 ± 0.045 | 0.775 ± 0.008 | 0.591 ± 0.082 | 0.823 ± 0.021 | 0.828 ± 0.004 | 0.855 ± 0.028 | 0.555 ± 0.035 | 0.893 ± 0.006 | 0.809 ± 0.028 | 0.434 ± 0.041 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 0.619 ± 0.013 | 0.786 ± 0.012 | 0.608 ± 0.042 | 0.842 ± 0.017 | 0.862 ± 0.020 | 0.817 ± 0.009 | 0.509 ± 0.035 | 0.903 ± 0.021 | 0.745 ± 0.043 | 0.396 ± 0.160 |
| bert | 3 | 0.743 ± 0.014 | 0.857 ± 0.006 | 0.660 ± 0.038 | 0.861 ± 0.008 | 0.897 ± 0.008 | 0.910 ± 0.007 | 0.566 ± 0.060 | 0.896 ± 0.003 | 0.712 ± 0.037 | 0.605 ± 0.107 |
| bert_hatexplain as_run (λ=100) | 3 | 0.732 ± 0.007 | 0.843 ± 0.010 | 0.675 ± 0.042 | 0.885 ± 0.015 | 0.869 ± 0.007 | 0.938 ± 0.009 | 0.607 ± 0.023 | 0.917 ± 0.008 | 0.815 ± 0.033 | 0.661 ± 0.072 |
| bert_hatexplain proposed (λ=100) | 3 | 0.688 ± 0.017 | 0.840 ± 0.010 | 0.703 ± 0.035 | 0.881 ± 0.012 | 0.869 ± 0.022 | 0.934 ± 0.009 | 0.638 ± 0.023 | 0.918 ± 0.018 | 0.865 ± 0.015 | 0.524 ± 0.011 |
| bert_hatexplain as_run (λ=0.001) | 3 | 0.734 ± 0.021 | 0.851 ± 0.016 | 0.679 ± 0.024 | 0.890 ± 0.006 | 0.897 ± 0.008 | 0.933 ± 0.004 | 0.657 ± 0.032 | 0.931 ± 0.012 | 0.847 ± 0.031 | 0.611 ± 0.028 |
| bert_hatexplain không giám sát (λ=0) | 3 | 0.744 ± 0.026 | 0.846 ± 0.009 | 0.699 ± 0.056 | 0.878 ± 0.033 | 0.891 ± 0.012 | 0.916 ± 0.015 | 0.636 ± 0.021 | 0.907 ± 0.005 | 0.832 ± 0.018 | 0.609 ± 0.009 |
| bert_hatexplain as_run (λ=10) | 3 | 0.737 ± 0.027 | 0.842 ± 0.021 | 0.693 ± 0.025 | 0.880 ± 0.011 | 0.887 ± 0.002 | 0.928 ± 0.013 | 0.617 ± 0.036 | 0.917 ± 0.006 | 0.806 ± 0.045 | 0.642 ± 0.090 |
| bert_hatexplain proposed (λ=10) | 3 | 0.697 ± 0.021 | 0.833 ± 0.011 | 0.701 ± 0.045 | 0.885 ± 0.018 | 0.868 ± 0.028 | 0.936 ± 0.007 | 0.623 ± 0.024 | 0.919 ± 0.017 | 0.861 ± 0.016 | 0.525 ± 0.014 |
| birnn_hatexplain as_run (λ=10) | 3 | 0.640 ± 0.011 | 0.790 ± 0.034 | 0.630 ± 0.081 | 0.849 ± 0.012 | 0.850 ± 0.006 | 0.852 ± 0.012 | 0.608 ± 0.016 | 0.896 ± 0.027 | 0.810 ± 0.037 | 0.434 ± 0.008 |
| birnn_hatexplain proposed (λ=1) | 3 | 0.629 ± 0.028 | 0.776 ± 0.021 | 0.541 ± 0.044 | 0.868 ± 0.003 | 0.854 ± 0.011 | 0.838 ± 0.016 | 0.554 ± 0.029 | 0.893 ± 0.018 | 0.776 ± 0.047 | 0.435 ± 0.060 |

### BNSP

| Nhóm | seed | African | Islam | Jewish | Homosexual | Women | Refugee | Arab | Caucasian | Asian | Hispanic |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birnn_attn | 3 | 0.843 ± 0.009 | 0.756 ± 0.018 | 0.907 ± 0.005 | 0.738 ± 0.007 | 0.655 ± 0.035 | 0.555 ± 0.016 | 0.850 ± 0.003 | 0.526 ± 0.047 | 0.651 ± 0.057 | 0.791 ± 0.042 |
| birnn_hatexplain as_run (λ=100) | 3 | 0.892 ± 0.007 | 0.793 ± 0.018 | 0.907 ± 0.009 | 0.766 ± 0.017 | 0.708 ± 0.021 | 0.600 ± 0.002 | 0.867 ± 0.006 | 0.561 ± 0.021 | 0.700 ± 0.047 | 0.887 ± 0.017 |
| birnn_hatexplain proposed (λ=100) | 3 | 0.871 ± 0.027 | 0.788 ± 0.006 | 0.902 ± 0.013 | 0.769 ± 0.026 | 0.689 ± 0.032 | 0.590 ± 0.036 | 0.822 ± 0.021 | 0.613 ± 0.034 | 0.755 ± 0.029 | 0.888 ± 0.010 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 0.849 ± 0.017 | 0.785 ± 0.008 | 0.883 ± 0.006 | 0.754 ± 0.026 | 0.716 ± 0.011 | 0.631 ± 0.017 | 0.857 ± 0.008 | 0.580 ± 0.041 | 0.657 ± 0.033 | 0.864 ± 0.026 |
| bert | 3 | 0.886 ± 0.014 | 0.849 ± 0.014 | 0.896 ± 0.003 | 0.828 ± 0.017 | 0.741 ± 0.013 | 0.710 ± 0.016 | 0.919 ± 0.014 | 0.687 ± 0.020 | 0.741 ± 0.028 | 0.925 ± 0.012 |
| bert_hatexplain as_run (λ=100) | 3 | 0.904 ± 0.011 | 0.878 ± 0.005 | 0.919 ± 0.005 | 0.834 ± 0.011 | 0.760 ± 0.026 | 0.670 ± 0.011 | 0.939 ± 0.002 | 0.702 ± 0.027 | 0.790 ± 0.016 | 0.904 ± 0.009 |
| bert_hatexplain proposed (λ=100) | 3 | 0.915 ± 0.008 | 0.877 ± 0.008 | 0.920 ± 0.022 | 0.839 ± 0.009 | 0.756 ± 0.016 | 0.634 ± 0.008 | 0.907 ± 0.001 | 0.691 ± 0.012 | 0.784 ± 0.035 | 0.925 ± 0.007 |
| bert_hatexplain as_run (λ=0.001) | 3 | 0.921 ± 0.004 | 0.880 ± 0.009 | 0.938 ± 0.012 | 0.849 ± 0.013 | 0.768 ± 0.014 | 0.668 ± 0.032 | 0.933 ± 0.007 | 0.661 ± 0.035 | 0.772 ± 0.019 | 0.940 ± 0.001 |
| bert_hatexplain không giám sát (λ=0) | 3 | 0.907 ± 0.009 | 0.874 ± 0.017 | 0.925 ± 0.012 | 0.841 ± 0.019 | 0.755 ± 0.007 | 0.696 ± 0.042 | 0.924 ± 0.011 | 0.695 ± 0.042 | 0.746 ± 0.038 | 0.935 ± 0.017 |
| bert_hatexplain as_run (λ=10) | 3 | 0.907 ± 0.021 | 0.868 ± 0.018 | 0.914 ± 0.012 | 0.847 ± 0.008 | 0.759 ± 0.016 | 0.682 ± 0.026 | 0.924 ± 0.014 | 0.685 ± 0.019 | 0.786 ± 0.032 | 0.918 ± 0.018 |
| bert_hatexplain proposed (λ=10) | 3 | 0.911 ± 0.010 | 0.883 ± 0.010 | 0.919 ± 0.028 | 0.838 ± 0.011 | 0.760 ± 0.014 | 0.639 ± 0.010 | 0.912 ± 0.004 | 0.698 ± 0.017 | 0.781 ± 0.033 | 0.925 ± 0.010 |
| birnn_hatexplain as_run (λ=10) | 3 | 0.887 ± 0.006 | 0.792 ± 0.008 | 0.899 ± 0.005 | 0.772 ± 0.018 | 0.730 ± 0.022 | 0.616 ± 0.014 | 0.871 ± 0.007 | 0.579 ± 0.012 | 0.660 ± 0.043 | 0.886 ± 0.013 |
| birnn_hatexplain proposed (λ=1) | 3 | 0.871 ± 0.012 | 0.795 ± 0.004 | 0.909 ± 0.018 | 0.749 ± 0.016 | 0.702 ± 0.017 | 0.631 ± 0.013 | 0.874 ± 0.013 | 0.591 ± 0.004 | 0.657 ± 0.046 | 0.871 ± 0.018 |

## 6. Theo độ dài bài (HateXplain-test: ≤ 5 từ so với dài hơn)

Độ dài bài = số từ của bài trong cache từ (từ ekphrasis mà các mô hình BiRNN thấy), cùng một cách đếm cho mọi nhóm. Với mô hình từ (BiRNN), bài ≤ 5 từ mất hết từ khi bỏ top 5, nên đầu vào comprehensiveness của nó rỗng. BERT giải thích theo WordPiece, còn nhóm độ dài đếm từ: một bài ≤ 5 từ có thể có hơn 5 WordPiece, nên vẫn còn token khi bỏ top 5. Acc và macro-F1 tính trên mọi bài test của nhóm độ dài; Token F1, AUPRC, Comp. và Suff. trên các bài toxic được giải thích (lượt 3 lớp có `explanations_top5.jsonl`).

| Nhóm | Lớp | seed | Độ dài | Số bài | Acc | Macro F1 | Bài toxic được giải thích | Token F1 | AUPRC | Comp. | Suff. ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| birnn_attn | 3 | 3 | <=5 | 112 | 0.619 ± 0.022 | 0.621 ± 0.027 | 71 | 0.671 ± 0.000 | 0.761 ± 0.014 | 0.325 ± 0.021 | 0.000 ± 0.000 |
| birnn_attn | 3 | 3 | >5 | 1812 | 0.613 ± 0.006 | 0.596 ± 0.009 | 1071 | 0.348 ± 0.009 | 0.629 ± 0.012 | 0.267 ± 0.013 | 0.004 ± 0.004 |
| birnn_attn | 2 | 3 | <=5 | 112 | 0.696 ± 0.018 | 0.685 ± 0.016 | – | – | – | – | – |
| birnn_attn | 2 | 3 | >5 | 1812 | 0.719 ± 0.008 | 0.707 ± 0.005 | – | – | – | – | – |
| birnn_hatexplain as_run (λ=100) | 3 | 3 | <=5 | 112 | 0.676 ± 0.031 | 0.671 ± 0.026 | 71 | 0.671 ± 0.000 | 0.978 ± 0.011 | 0.445 ± 0.074 | 0.000 ± 0.000 |
| birnn_hatexplain as_run (λ=100) | 3 | 3 | >5 | 1812 | 0.638 ± 0.013 | 0.617 ± 0.011 | 1071 | 0.493 ± 0.003 | 0.832 ± 0.005 | 0.266 ± 0.079 | 0.032 ± 0.027 |
| birnn_hatexplain as_run (λ=100) | 2 | 3 | <=5 | 112 | 0.744 ± 0.051 | 0.737 ± 0.048 | – | – | – | – | – |
| birnn_hatexplain as_run (λ=100) | 2 | 3 | >5 | 1812 | 0.735 ± 0.012 | 0.734 ± 0.011 | – | – | – | – | – |
| birnn_hatexplain proposed (λ=100) | 3 | 3 | <=5 | 112 | 0.673 ± 0.010 | 0.669 ± 0.012 | 71 | 0.671 ± 0.000 | 0.985 ± 0.006 | 0.491 ± 0.065 | 0.000 ± 0.000 |
| birnn_hatexplain proposed (λ=100) | 3 | 3 | >5 | 1812 | 0.599 ± 0.031 | 0.588 ± 0.023 | 1071 | 0.498 ± 0.006 | 0.840 ± 0.008 | 0.195 ± 0.033 | -0.022 ± 0.024 |
| birnn_hatexplain proposed (λ=100) | 2 | 3 | <=5 | 112 | 0.777 ± 0.015 | 0.762 ± 0.016 | – | – | – | – | – |
| birnn_hatexplain proposed (λ=100) | 2 | 3 | >5 | 1812 | 0.726 ± 0.012 | 0.720 ± 0.010 | – | – | – | – | – |
| birnn_hatexplain b1_only (λ=100) | 3 | 3 | <=5 | 112 | 0.667 ± 0.019 | 0.659 ± 0.019 | 71 | 0.671 ± 0.000 | 0.981 ± 0.009 | 0.510 ± 0.038 | 0.000 ± 0.000 |
| birnn_hatexplain b1_only (λ=100) | 3 | 3 | >5 | 1812 | 0.624 ± 0.002 | 0.611 ± 0.003 | 1071 | 0.505 ± 0.002 | 0.853 ± 0.003 | 0.286 ± 0.040 | 0.028 ± 0.017 |
| birnn_hatexplain b2_only (λ=100) | 3 | 3 | <=5 | 112 | 0.682 ± 0.005 | 0.683 ± 0.004 | 71 | 0.671 ± 0.000 | 0.972 ± 0.010 | 0.308 ± 0.026 | 0.000 ± 0.000 |
| birnn_hatexplain b2_only (λ=100) | 3 | 3 | >5 | 1812 | 0.624 ± 0.014 | 0.614 ± 0.012 | 1071 | 0.478 ± 0.001 | 0.813 ± 0.003 | 0.231 ± 0.029 | -0.003 ± 0.008 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 3 | <=5 | 112 | 0.688 ± 0.015 | 0.681 ± 0.015 | 71 | 0.671 ± 0.000 | 0.904 ± 0.031 | 0.475 ± 0.066 | 0.000 ± 0.000 |
| birnn_hatexplain không giám sát (λ=0) | 3 | 3 | >5 | 1812 | 0.627 ± 0.019 | 0.611 ± 0.024 | 1071 | 0.412 ± 0.004 | 0.711 ± 0.011 | 0.282 ± 0.039 | 0.037 ± 0.017 |
| birnn_hatexplain không giám sát (λ=0) | 2 | 3 | <=5 | 112 | 0.780 ± 0.010 | 0.768 ± 0.011 | – | – | – | – | – |
| birnn_hatexplain không giám sát (λ=0) | 2 | 3 | >5 | 1812 | 0.728 ± 0.012 | 0.722 ± 0.009 | – | – | – | – | – |
| birnn_hatexplain as_run (λ=1) | 3 | 1 | <=5 | 112 | 0.670 ± – | 0.667 ± – | 71 | 0.671 ± – | 0.935 ± – | 0.415 ± – | 0.000 ± – |
| birnn_hatexplain as_run (λ=1) | 3 | 1 | >5 | 1812 | 0.634 ± – | 0.608 ± – | 1071 | 0.432 ± – | 0.740 ± – | 0.221 ± – | 0.016 ± – |
| birnn_hatexplain proposed (λ=1) | 3 | 3 | <=5 | 112 | 0.696 ± 0.009 | 0.693 ± 0.013 | 71 | 0.671 ± 0.000 | 0.986 ± 0.004 | 0.419 ± 0.022 | 0.000 ± 0.000 |
| birnn_hatexplain proposed (λ=1) | 3 | 3 | >5 | 1812 | 0.642 ± 0.002 | 0.625 ± 0.007 | 1071 | 0.497 ± 0.003 | 0.839 ± 0.004 | 0.201 ± 0.005 | -0.025 ± 0.006 |
| birnn_hatexplain as_run (λ=10) | 3 | 3 | <=5 | 112 | 0.705 ± 0.056 | 0.702 ± 0.054 | 71 | 0.671 ± 0.000 | 0.984 ± 0.007 | 0.489 ± 0.082 | 0.000 ± 0.000 |
| birnn_hatexplain as_run (λ=10) | 3 | 3 | >5 | 1812 | 0.639 ± 0.004 | 0.621 ± 0.003 | 1071 | 0.466 ± 0.003 | 0.789 ± 0.008 | 0.262 ± 0.026 | 0.012 ± 0.007 |
| birnn_hatexplain proposed (λ=10) | 3 | 1 | <=5 | 112 | 0.688 ± – | 0.686 ± – | 71 | 0.671 ± – | 0.985 ± – | 0.426 ± – | 0.000 ± – |
| birnn_hatexplain proposed (λ=10) | 3 | 1 | >5 | 1812 | 0.625 ± – | 0.601 ± – | 1071 | 0.503 ± – | 0.846 ± – | 0.151 ± – | -0.014 ± – |
| bert_hatexplain_released (R0) | 3 | 1 | <=5 | 112 | 0.732 ± – | 0.736 ± – | 71 | 0.614 ± – | 0.727 ± – | 0.496 ± – | 0.050 ± – |
| bert_hatexplain_released (R0) | 3 | 1 | >5 | 1812 | 0.671 ± – | 0.661 ± – | 1071 | 0.456 ± – | 0.713 ± – | 0.393 ± – | 0.038 ± – |
| bert | 3 | 3 | <=5 | 112 | 0.765 ± 0.031 | 0.763 ± 0.031 | 71 | 0.613 ± 0.046 | 0.644 ± 0.109 | 0.582 ± 0.063 | 0.114 ± 0.072 |
| bert | 3 | 3 | >5 | 1812 | 0.693 ± 0.002 | 0.672 ± 0.011 | 1071 | 0.372 ± 0.063 | 0.572 ± 0.070 | 0.369 ± 0.121 | 0.201 ± 0.126 |
| bert | 2 | 3 | <=5 | 112 | 0.798 ± 0.041 | 0.773 ± 0.059 | – | – | – | – | – |
| bert | 2 | 3 | >5 | 1812 | 0.782 ± 0.005 | 0.775 ± 0.005 | – | – | – | – | – |
| bert_hatexplain as_run (λ=100) | 3 | 3 | <=5 | 112 | 0.756 ± 0.014 | 0.756 ± 0.014 | 71 | 0.768 ± 0.016 | 0.980 ± 0.008 | 0.653 ± 0.063 | 0.022 ± 0.010 |
| bert_hatexplain as_run (λ=100) | 3 | 3 | >5 | 1812 | 0.682 ± 0.002 | 0.674 ± 0.001 | 1071 | 0.548 ± 0.011 | 0.855 ± 0.012 | 0.550 ± 0.039 | 0.061 ± 0.018 |
| bert_hatexplain as_run (λ=100) | 2 | 3 | <=5 | 112 | 0.845 ± 0.014 | 0.829 ± 0.013 | – | – | – | – | – |
| bert_hatexplain as_run (λ=100) | 2 | 3 | >5 | 1812 | 0.790 ± 0.005 | 0.780 ± 0.006 | – | – | – | – | – |
| bert_hatexplain proposed (λ=100) | 3 | 3 | <=5 | 112 | 0.759 ± 0.024 | 0.761 ± 0.024 | 71 | 0.781 ± 0.005 | 0.988 ± 0.005 | 0.680 ± 0.005 | 0.024 ± 0.006 |
| bert_hatexplain proposed (λ=100) | 3 | 3 | >5 | 1812 | 0.680 ± 0.005 | 0.672 ± 0.004 | 1071 | 0.581 ± 0.001 | 0.909 ± 0.002 | 0.525 ± 0.031 | 0.064 ± 0.017 |
| bert_hatexplain proposed (λ=100) | 2 | 3 | <=5 | 112 | 0.833 ± 0.010 | 0.819 ± 0.010 | – | – | – | – | – |
| bert_hatexplain proposed (λ=100) | 2 | 3 | >5 | 1812 | 0.790 ± 0.005 | 0.783 ± 0.003 | – | – | – | – | – |
| bert_hatexplain as_run (λ=0.001) | 3 | 3 | <=5 | 112 | 0.744 ± 0.022 | 0.744 ± 0.025 | 71 | 0.577 ± 0.066 | 0.643 ± 0.059 | 0.602 ± 0.023 | 0.181 ± 0.097 |
| bert_hatexplain as_run (λ=0.001) | 3 | 3 | >5 | 1812 | 0.690 ± 0.015 | 0.678 ± 0.013 | 1071 | 0.402 ± 0.029 | 0.626 ± 0.027 | 0.430 ± 0.057 | 0.196 ± 0.103 |
| bert_hatexplain as_run (λ=0.001) | 2 | 3 | <=5 | 112 | 0.812 ± 0.039 | 0.795 ± 0.042 | – | – | – | – | – |
| bert_hatexplain as_run (λ=0.001) | 2 | 3 | >5 | 1812 | 0.793 ± 0.004 | 0.788 ± 0.004 | – | – | – | – | – |
| bert_hatexplain b1_only (λ=100) | 3 | 3 | <=5 | 112 | 0.723 ± 0.015 | 0.726 ± 0.013 | 71 | 0.781 ± 0.005 | 0.985 ± 0.004 | 0.708 ± 0.014 | 0.032 ± 0.006 |
| bert_hatexplain b1_only (λ=100) | 3 | 3 | >5 | 1812 | 0.684 ± 0.004 | 0.676 ± 0.004 | 1071 | 0.586 ± 0.001 | 0.919 ± 0.001 | 0.538 ± 0.027 | 0.067 ± 0.012 |
| bert_hatexplain b2_only (λ=100) | 3 | 3 | <=5 | 112 | 0.729 ± 0.042 | 0.732 ± 0.039 | 71 | 0.765 ± 0.010 | 0.973 ± 0.009 | 0.609 ± 0.013 | 0.008 ± 0.005 |
| bert_hatexplain b2_only (λ=100) | 3 | 3 | >5 | 1812 | 0.667 ± 0.010 | 0.661 ± 0.010 | 1071 | 0.535 ± 0.013 | 0.839 ± 0.018 | 0.514 ± 0.015 | 0.042 ± 0.002 |
| bert_hatexplain không giám sát (λ=0) | 3 | 3 | <=5 | 112 | 0.762 ± 0.029 | 0.762 ± 0.030 | 71 | 0.566 ± 0.035 | 0.607 ± 0.109 | 0.606 ± 0.030 | 0.201 ± 0.066 |
| bert_hatexplain không giám sát (λ=0) | 3 | 3 | >5 | 1812 | 0.688 ± 0.007 | 0.677 ± 0.004 | 1071 | 0.400 ± 0.016 | 0.604 ± 0.079 | 0.425 ± 0.048 | 0.182 ± 0.063 |
| bert_hatexplain không giám sát (λ=0) | 2 | 3 | <=5 | 112 | 0.821 ± 0.015 | 0.804 ± 0.020 | – | – | – | – | – |
| bert_hatexplain không giám sát (λ=0) | 2 | 3 | >5 | 1812 | 0.788 ± 0.000 | 0.782 ± 0.002 | – | – | – | – | – |
| bert_hatexplain as_run (λ=1) | 3 | 1 | <=5 | 112 | 0.750 ± – | 0.749 ± – | 71 | 0.734 ± – | 0.955 ± – | 0.648 ± – | 0.042 ± – |
| bert_hatexplain as_run (λ=1) | 3 | 1 | >5 | 1812 | 0.681 ± – | 0.671 ± – | 1071 | 0.539 ± – | 0.827 ± – | 0.520 ± – | 0.067 ± – |
| bert_hatexplain proposed (λ=1) | 3 | 1 | <=5 | 112 | 0.777 ± – | 0.777 ± – | 71 | 0.786 ± – | 0.993 ± – | 0.660 ± – | 0.022 ± – |
| bert_hatexplain proposed (λ=1) | 3 | 1 | >5 | 1812 | 0.695 ± – | 0.682 ± – | 1071 | 0.582 ± – | 0.910 ± – | 0.509 ± – | 0.083 ± – |
| bert_hatexplain as_run (λ=10) | 3 | 3 | <=5 | 112 | 0.768 ± 0.024 | 0.767 ± 0.023 | 71 | 0.778 ± 0.013 | 0.988 ± 0.006 | 0.647 ± 0.023 | 0.020 ± 0.007 |
| bert_hatexplain as_run (λ=10) | 3 | 3 | >5 | 1812 | 0.692 ± 0.007 | 0.682 ± 0.008 | 1071 | 0.559 ± 0.012 | 0.868 ± 0.020 | 0.510 ± 0.042 | 0.047 ± 0.025 |
| bert_hatexplain proposed (λ=10) | 3 | 3 | <=5 | 112 | 0.753 ± 0.022 | 0.757 ± 0.020 | 71 | 0.779 ± 0.006 | 0.983 ± 0.011 | 0.672 ± 0.013 | 0.044 ± 0.008 |
| bert_hatexplain proposed (λ=10) | 3 | 3 | >5 | 1812 | 0.689 ± 0.005 | 0.679 ± 0.002 | 1071 | 0.580 ± 0.003 | 0.906 ± 0.005 | 0.544 ± 0.019 | 0.071 ± 0.009 |
| bert_hatexplain as_run (λ=10) | 2 | 3 | <=5 | 112 | 0.821 ± 0.009 | 0.804 ± 0.014 | – | – | – | – | – |
| bert_hatexplain as_run (λ=10) | 2 | 3 | >5 | 1812 | 0.794 ± 0.006 | 0.788 ± 0.006 | – | – | – | – | – |
| bert_hatexplain proposed (λ=10) | 2 | 3 | <=5 | 112 | 0.839 ± 0.000 | 0.824 ± 0.002 | – | – | – | – | – |
| bert_hatexplain proposed (λ=10) | 2 | 3 | >5 | 1812 | 0.788 ± 0.005 | 0.780 ± 0.004 | – | – | – | – | – |
| birnn_hatexplain as_run (λ=10) | 2 | 3 | <=5 | 112 | 0.741 ± 0.027 | 0.733 ± 0.026 | – | – | – | – | – |
| birnn_hatexplain as_run (λ=10) | 2 | 3 | >5 | 1812 | 0.743 ± 0.003 | 0.740 ± 0.004 | – | – | – | – | – |
| birnn_hatexplain proposed (λ=1) | 2 | 3 | <=5 | 112 | 0.732 ± 0.050 | 0.725 ± 0.045 | – | – | – | – | – |
| birnn_hatexplain proposed (λ=1) | 2 | 3 | >5 | 1812 | 0.737 ± 0.008 | 0.734 ± 0.007 | – | – | – | – | – |
