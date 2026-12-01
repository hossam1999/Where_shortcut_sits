# P9 SilverLining — diagnostics (A57 item 2; machine 5; findings only, no verdict)

A57 disclosure: the diagnostics were added after released-algorithm results with the paper's settings were seen; they change no run.

## 1. The debiaser's own counter-shortcut AUROC, and its attention on the letters

Each trained debiaser (their best.pth = best clean-validation AUROC): its own class head on test_counter, as their code scored it once at the end of the debiaser training (test_counter.npz; not re-scored): AUROC on the counter-shortcut half (a debiaser that learned the shortcut scores near 0) and on the clean half. Attention: last attention layer averaged over queries (their `get_top_k` score) on the first 20 shortcut images of the VALIDATION split; share of the attention mass on the patches that contain letter pixels ("R" for class 0, "L" for class 1, drawn by their own `apply_bias`), its uniform expectation (= letter patches / all patches), and how many of the 20 images have a letter patch among their own top-k (their k). Contact sheets (image | heat map) are kept on the machine, not committed (X-ray pixels).

| configuration | setting | debiaser | seed | selected epoch (index) | sel. clean-val AUROC | debiaser counter-shortcut AUROC | clean half | patch / k | letter-patch attention share (min–max) | uniform | top-k hits a letter (of 20) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A49 (paper settings) | pnu_both | spectral | 10 | 1 | 0.9333 | 0.604 | 0.867 | 14 / 1 | n/a (spectral input) | — | — |
| A49 (paper settings) | pnu_both | spectral_then_spatial | 10 | 2 | 0.8165 | 0.106 | 0.784 | 14 / 2 | 0.017 (0.005–0.020) | 0.0207 | 0 |
| A49 (paper settings) | pnu_spectral | spectral | 10 | 17 | 0.9366 | 0.739 | 0.871 | 14 / 1 | n/a (spectral input) | — | — |
| A52 (paper cleaning) | pnu_both | spectral_then_spatial | 10 | 16 | 0.8861 | 0.330 | 0.852 | 14 / 2 | 0.019 (0.006–0.059) | 0.0207 | 1 |
| released defaults | pnu_both | spectral | 10 | 1 | 0.9274 | 0.499 | 0.863 | 7 / 8 | n/a (spectral input) | — | — |
| released defaults | pnu_both | spectral_then_spatial | 10 | 5 | 0.8636 | 0.060 | 0.797 | 7 / 8 | 0.004 (0.001–0.010) | 0.0070 | 0 |
| released defaults | pnu_spatial | spatial | 10 | 3 | 0.8577 | 0.000 | 0.832 | 7 / 8 | 0.118 (0.002–0.386) | 0.0070 | 7 |
| released defaults | pnu_spatial | spatial | 11 | 1 | 0.8719 | 0.000 | 0.810 | 7 / 8 | 0.122 (0.000–0.461) | 0.0070 | 6 |
| released defaults | pnu_spatial | spatial | 12 | 10 | 0.9262 | 0.000 | 0.861 | 7 / 8 | 0.175 (0.001–0.623) | 0.0070 | 6 |
| released defaults | pnu_spatial | spectral | 10 | 10 | 0.9320 | 0.693 | 0.852 | 7 / 8 | n/a (spectral input) | — | — |
| released defaults | pnu_spatial | spectral | 11 | 4 | 0.9345 | 0.395 | 0.859 | 7 / 8 | n/a (spectral input) | — | — |
| released defaults | pnu_spatial | spectral | 12 | 3 | 0.9323 | 0.778 | 0.858 | 7 / 8 | n/a (spectral input) | — | — |
| released defaults | pnu_spatial | spectral_then_spatial | 10 | 2 | 0.9270 | 0.000 | 0.817 | 7 / 8 | 0.336 (0.001–0.959) | 0.0070 | 10 |
| released defaults | pnu_spatial | spectral_then_spatial | 11 | 8 | 0.8671 | 0.000 | 0.778 | 7 / 8 | 0.114 (0.007–0.219) | 0.0070 | 18 |
| released defaults | pnu_spatial | spectral_then_spatial | 12 | 0 | 0.9271 | 0.872 | 0.896 | 7 / 8 | 0.006 (0.001–0.031) | 0.0070 | 0 |
| released defaults | pnu_spectral | spatial | 10 | 14 | 0.8875 | 0.198 | 0.825 | 7 / 8 | n/a (spectral input) | — | — |
| released defaults | pnu_spectral | spatial | 11 | 3 | 0.8909 | 0.266 | 0.861 | 7 / 8 | n/a (spectral input) | — | — |
| released defaults | pnu_spectral | spatial | 12 | 5 | 0.8639 | 0.252 | 0.847 | 7 / 8 | n/a (spectral input) | — | — |
| released defaults | pnu_spectral | spectral | 10 | 9 | 0.9317 | 0.725 | 0.861 | 7 / 8 | n/a (spectral input) | — | — |
| released defaults | pnu_spectral | spectral | 11 | 2 | 0.9316 | 0.736 | 0.864 | 7 / 8 | n/a (spectral input) | — | — |
| released defaults | pnu_spectral | spectral | 12 | 5 | 0.9256 | 0.714 | 0.845 | 7 / 8 | n/a (spectral input) | — | — |
| released defaults | pnu_spectral | spectral_then_spatial | 10 | 0 | 0.9147 | 0.579 | 0.871 | 7 / 8 | n/a (spectral input) | — | — |
| released defaults | pnu_spectral | spectral_then_spatial | 11 | 2 | 0.9216 | 0.566 | 0.865 | 7 / 8 | n/a (spectral input) | — | — |
| released defaults | pnu_spectral | spectral_then_spatial | 12 | 2 | 0.8826 | 0.392 | 0.849 | 7 / 8 | n/a (spectral input) | — | — |

Machine 3's debiasers (A49 runs on pnu_spatial and pnu_spectral) were not kept (machine 3 destroyed; A49 checkpoints rule), so they could not be diagnosed here.

## 2. Synthetic patch-index test

**All cases pass** (12 cases, patch 7 and 14). A single bright pixel in patch k (row-major) is found at index k by their `patchify`; a stub debiaser whose attention is concentrated on key k, passed through their `BiasLearner.get_top_k` and `perform_spatial_debiasing(strategy='remove_union')`, masks exactly that patch on the shortcut image (the mark is removed) and leaves the image with bias label 0 untouched.

| patch | index k | (row, col) | patchify index of the mark | masked region = patch k | mark removed | unbiased image untouched |
|---|---|---|---|---|---|---|
| 7 | 0 | (0, 0) | 0 | True | True | True |
| 7 | 31 | (0, 31) | 31 | True | True | True |
| 7 | 522 | (16, 10) | 522 | True | True | True |
| 7 | 992 | (31, 0) | 992 | True | True | True |
| 7 | 1023 | (31, 31) | 1023 | True | True | True |
| 7 | 37 | (1, 5) | 37 | True | True | True |
| 14 | 0 | (0, 0) | 0 | True | True | True |
| 14 | 15 | (0, 15) | 15 | True | True | True |
| 14 | 133 | (8, 5) | 133 | True | True | True |
| 14 | 240 | (15, 0) | 240 | True | True | True |
| 14 | 255 | (15, 15) | 255 | True | True | True |
| 14 | 37 | (2, 5) | 37 | True | True | True |

## 3. `port.patch`, line by line

See `port_review.md` (7 changes in 5 files; **none touches the method**: two paths, three import guards for modules the release does not contain, one command-line argument the release reads but never defines).

## 4. Clean-validation AUROC per epoch and the selected epoch of every run

Their selection: the epoch with the best clean-validation AUROC (`auc_ub` on the validation images without a shortcut; `*` in their log). Epoch indices from 0. Machine 5's runs (their log lines):

| run | epochs run | selected epoch | selected clean-val AUROC | clean-val AUROC per epoch |
|---|---|---|---|---|
| a49_pnu_both_10_slvr_spectral_db_train | 18 | 1 | 0.9333 | 0.923 0.933 0.924 0.924 0.917 0.921 0.916 0.916 0.917 0.918 0.916 0.923 0.921 0.921 0.922 0.921 0.921 0.921 |
| a49_pnu_both_10_slvr_spectral_then_spatial_db_train | 19 | 2 | 0.8165 | 0.500 0.565 0.817 0.488 0.814 0.779 0.796 0.777 0.683 0.583 0.638 0.531 0.504 0.560 0.682 0.634 0.629 0.609 0.650 |
| a49_pnu_both_10_slvr_spectral_then_spatial_erm_train | 20 | 16 | 0.9803 | 0.888 0.939 0.941 0.910 0.955 0.963 0.971 0.974 0.976 0.976 0.975 0.978 0.979 0.980 0.980 0.980 0.980 0.980 0.979 0.979 |
| a49_pnu_spectral_10_slvr_spectral_db_train | 20 | 17 | 0.9366 | 0.926 0.925 0.921 0.923 0.921 0.920 0.921 0.924 0.920 0.922 0.918 0.930 0.927 0.929 0.933 0.931 0.932 0.937 0.935 0.936 |
| a52_pnu_both_10_slvr_spectral_then_spatial_db_train | 20 | 16 | 0.8861 | 0.795 0.702 0.748 0.806 0.554 0.787 0.715 0.690 0.781 0.803 0.647 0.856 0.872 0.878 0.879 0.874 0.886 0.878 0.877 0.880 |
| a52_pnu_both_10_slvr_spectral_then_spatial_erm_train | 20 | 16 | 0.9783 | 0.865 0.860 0.935 0.940 0.941 0.937 0.932 0.969 0.967 0.970 0.972 0.974 0.974 0.962 0.977 0.978 0.978 0.977 0.978 0.977 |
| a52_pnu_spectral_10_slvr_spectral_erm_train | 20 | 14 | 0.9638 | 0.907 0.957 0.949 0.921 0.919 0.951 0.964 0.950 0.958 0.961 0.955 0.964 0.961 0.961 0.964 0.963 0.962 0.963 0.962 0.964 |
| rd_pnu_both_10_slvr_spectral_db_train | 15 | 1 | 0.9274 | 0.922 0.927 0.576 0.923 0.854 0.922 0.919 0.918 0.906 0.908 0.909 0.909 0.908 0.906 0.905 |
| rd_pnu_both_10_slvr_spectral_then_spatial_db_train | 15 | 5 | 0.8636 | 0.730 0.671 0.814 0.694 0.773 0.864 0.857 0.809 0.777 0.789 0.800 0.797 0.787 0.752 0.740 |
| rd_pnu_both_10_slvr_spectral_then_spatial_erm_train | 15 | 14 | 0.9621 | 0.923 0.849 0.938 0.898 0.941 0.935 0.905 0.940 0.955 0.946 0.960 0.953 0.947 0.961 0.962 |
| rd_pnu_spatial_10_erm_train | 15 | 8 | 0.9719 | 0.949 0.742 0.965 0.946 0.943 0.940 0.960 0.970 0.972 0.972 0.972 0.972 0.970 0.963 0.966 |
| rd_pnu_spatial_10_slvr_spatial_db_train | 15 | 3 | 0.8577 | 0.565 0.824 0.822 0.858 0.795 0.744 0.791 0.729 0.725 0.748 0.734 0.739 0.738 0.748 0.746 |
| rd_pnu_spatial_10_slvr_spatial_erm_train | 15 | 11 | 0.9857 | 0.960 0.966 0.966 0.957 0.972 0.973 0.977 0.985 0.980 0.967 0.985 0.986 0.985 0.986 0.985 |
| rd_pnu_spatial_10_slvr_spectral_db_train | 15 | 10 | 0.9320 | 0.915 0.924 0.531 0.519 0.923 0.336 0.913 0.929 0.926 0.924 0.932 0.924 0.924 0.924 0.924 |
| rd_pnu_spatial_10_slvr_spectral_erm_train | 15 | 11 | 0.9745 | 0.956 0.564 0.971 0.967 0.969 0.925 0.964 0.970 0.969 0.972 0.969 0.975 0.970 0.970 0.970 |
| rd_pnu_spatial_10_slvr_spectral_then_spatial_db_train | 15 | 2 | 0.9270 | 0.722 0.888 0.927 0.888 0.881 0.880 0.877 0.875 0.873 0.875 0.875 0.874 0.875 0.873 0.876 |
| rd_pnu_spatial_10_slvr_spectral_then_spatial_erm_train | 15 | 13 | 0.9838 | 0.931 0.953 0.926 0.886 0.971 0.950 0.976 0.960 0.968 0.967 0.981 0.983 0.983 0.984 0.983 |
| rd_pnu_spatial_11_erm_train | 15 | 11 | 0.9821 | 0.858 0.964 0.857 0.971 0.962 0.974 0.942 0.970 0.928 0.976 0.979 0.982 0.980 0.981 0.982 |
| rd_pnu_spatial_11_slvr_spatial_db_train | 15 | 1 | 0.8719 | 0.808 0.872 0.512 0.806 0.834 0.744 0.742 0.757 0.753 0.753 0.744 0.749 0.757 0.746 0.753 |
| rd_pnu_spatial_11_slvr_spatial_erm_train | 15 | 14 | 0.9796 | 0.884 0.949 0.882 0.967 0.960 0.965 0.970 0.963 0.969 0.974 0.976 0.978 0.978 0.978 0.980 |
| rd_pnu_spatial_11_slvr_spectral_db_train | 15 | 4 | 0.9345 | 0.924 0.929 0.929 0.932 0.934 0.835 0.922 0.918 0.920 0.927 0.925 0.925 0.924 0.925 0.924 |
| rd_pnu_spatial_11_slvr_spectral_erm_train | 15 | 11 | 0.9761 | 0.862 0.859 0.968 0.881 0.966 0.958 0.919 0.972 0.975 0.976 0.975 0.976 0.976 0.973 0.974 |
| rd_pnu_spatial_11_slvr_spectral_then_spatial_db_train | 15 | 8 | 0.8671 | 0.614 0.745 0.676 0.610 0.744 0.747 0.837 0.857 0.867 0.852 0.851 0.853 0.857 0.854 0.847 |
| rd_pnu_spatial_11_slvr_spectral_then_spatial_erm_train | 15 | 9 | 0.9872 | 0.958 0.958 0.939 0.966 0.973 0.908 0.966 0.981 0.951 0.987 0.978 0.979 0.978 0.982 0.982 |
| rd_pnu_spatial_12_erm_train | 15 | 6 | 0.9832 | 0.935 0.945 0.969 0.944 0.963 0.960 0.983 0.980 0.980 0.980 0.980 0.978 0.981 0.981 0.980 |
| rd_pnu_spatial_12_slvr_spatial_db_train | 15 | 10 | 0.9262 | 0.884 0.575 0.830 0.634 0.685 0.835 0.227 0.662 0.460 0.865 0.926 0.539 0.694 0.752 0.786 |
| rd_pnu_spatial_12_slvr_spatial_erm_train | 15 | 8 | 0.9800 | 0.828 0.958 0.975 0.894 0.943 0.957 0.972 0.979 0.980 0.979 0.979 0.978 0.973 0.976 0.977 |
| rd_pnu_spatial_12_slvr_spectral_db_train | 15 | 3 | 0.9323 | 0.928 0.925 0.926 0.932 0.930 0.913 0.902 0.870 0.852 0.871 0.763 0.829 0.739 0.869 0.850 |
| rd_pnu_spatial_12_slvr_spectral_erm_train | 15 | 3 | 0.9785 | 0.955 0.967 0.852 0.979 0.971 0.962 0.958 0.936 0.956 0.973 0.972 0.968 0.973 0.977 0.973 |
| rd_pnu_spatial_12_slvr_spectral_then_spatial_db_train | 15 | 0 | 0.9271 | 0.927 0.712 0.630 0.652 0.618 0.662 0.773 0.825 0.666 0.547 0.791 0.828 0.826 0.898 0.868 |
| rd_pnu_spatial_12_slvr_spectral_then_spatial_erm_train | 15 | 13 | 0.9805 | 0.950 0.876 0.954 0.926 0.963 0.967 0.962 0.967 0.969 0.973 0.973 0.977 0.980 0.981 0.980 |
| rd_pnu_spectral_10_slvr_spatial_db_train | 15 | 14 | 0.8875 | 0.876 0.600 0.675 0.766 0.838 0.852 0.870 0.848 0.856 0.873 0.879 0.879 0.886 0.884 0.887 |
| rd_pnu_spectral_10_slvr_spatial_erm_train | 15 | 14 | 0.9678 | 0.824 0.952 0.958 0.958 0.961 0.961 0.923 0.960 0.964 0.963 0.964 0.963 0.968 0.968 0.968 |
| rd_pnu_spectral_10_slvr_spectral_db_train | 15 | 9 | 0.9317 | 0.884 0.895 0.924 0.921 0.926 0.931 0.932 0.931 0.931 0.932 0.924 0.929 0.929 0.930 0.931 |
| rd_pnu_spectral_10_slvr_spectral_erm_train | 15 | 10 | 0.9824 | 0.857 0.938 0.939 0.964 0.964 0.970 0.961 0.973 0.973 0.977 0.982 0.979 0.981 0.981 0.981 |
| rd_pnu_spectral_10_slvr_spectral_then_spatial_db_train | 15 | 0 | 0.9147 | 0.915 0.903 0.912 0.471 0.865 0.856 0.842 0.843 0.547 0.719 0.824 0.792 0.811 0.805 0.817 |
| rd_pnu_spectral_10_slvr_spectral_then_spatial_erm_train | 15 | 12 | 0.9728 | 0.925 0.948 0.947 0.956 0.947 0.960 0.970 0.968 0.967 0.966 0.966 0.969 0.973 0.972 0.972 |
| rd_pnu_spectral_11_slvr_spatial_db_train | 15 | 3 | 0.8909 | 0.879 0.878 0.872 0.891 0.868 0.878 0.883 0.875 0.850 0.880 0.860 0.887 0.853 0.864 0.880 |
| rd_pnu_spectral_11_slvr_spatial_erm_train | 15 | 11 | 0.9716 | 0.853 0.961 0.914 0.959 0.961 0.952 0.969 0.968 0.965 0.968 0.964 0.972 0.969 0.969 0.966 |
| rd_pnu_spectral_11_slvr_spectral_db_train | 15 | 2 | 0.9316 | 0.916 0.917 0.932 0.926 0.923 0.925 0.921 0.920 0.920 0.922 0.926 0.926 0.923 0.924 0.925 |
| rd_pnu_spectral_11_slvr_spectral_erm_train | 15 | 14 | 0.9788 | 0.959 0.699 0.955 0.939 0.964 0.965 0.961 0.960 0.965 0.971 0.975 0.978 0.979 0.977 0.979 |
| rd_pnu_spectral_11_slvr_spectral_then_spatial_db_train | 15 | 2 | 0.9216 | 0.910 0.896 0.922 0.909 0.702 0.536 0.702 0.776 0.778 0.863 0.834 0.530 0.681 0.510 0.653 |
| rd_pnu_spectral_11_slvr_spectral_then_spatial_erm_train | 15 | 14 | 0.9793 | 0.960 0.949 0.961 0.970 0.940 0.971 0.971 0.964 0.962 0.968 0.972 0.974 0.977 0.979 0.979 |
| rd_pnu_spectral_12_slvr_spatial_db_train | 15 | 5 | 0.8639 | 0.658 0.807 0.860 0.600 0.848 0.864 0.851 0.863 0.842 0.514 0.639 0.790 0.825 0.816 0.842 |
| rd_pnu_spectral_12_slvr_spatial_erm_train | 15 | 14 | 0.9718 | 0.936 0.931 0.960 0.958 0.968 0.929 0.955 0.943 0.927 0.955 0.967 0.930 0.967 0.967 0.972 |
| rd_pnu_spectral_12_slvr_spectral_db_train | 15 | 5 | 0.9256 | 0.924 0.923 0.912 0.922 0.920 0.926 0.924 0.924 0.924 0.924 0.924 0.924 0.925 0.923 0.921 |
| rd_pnu_spectral_12_slvr_spectral_erm_train | 15 | 14 | 0.9698 | 0.944 0.955 0.951 0.870 0.944 0.925 0.939 0.966 0.957 0.964 0.965 0.966 0.967 0.967 0.970 |
| rd_pnu_spectral_12_slvr_spectral_then_spatial_db_train | 15 | 2 | 0.8826 | 0.841 0.854 0.883 0.853 0.551 0.852 0.825 0.839 0.849 0.853 0.848 0.830 0.842 0.829 0.830 |
| rd_pnu_spectral_12_slvr_spectral_then_spatial_erm_train | 15 | 12 | 0.9644 | 0.587 0.933 0.953 0.942 0.953 0.963 0.936 0.959 0.959 0.960 0.958 0.961 0.964 0.963 0.963 |
| rdloc_pnu_spatial_loc_10_erm_train | 15 | 9 | 0.9748 | 0.914 0.941 0.959 0.944 0.968 0.932 0.969 0.970 0.974 0.975 0.974 0.968 0.974 0.973 0.972 |
| rdloc_pnu_spatial_loc_10_slvr_spectral_db_train | 15 | 1 | 0.9306 | 0.926 0.931 0.926 0.925 0.908 0.895 0.904 0.893 0.818 0.827 0.871 0.785 0.634 0.820 0.754 |
| rdloc_pnu_spatial_loc_10_slvr_spectral_then_spatial_db_train | 15 | 0 | 0.8019 | 0.802 0.573 0.578 0.573 0.565 0.559 0.556 0.559 0.564 0.562 0.564 0.563 0.562 0.566 0.565 |
| rdloc_pnu_spatial_loc_10_slvr_spectral_then_spatial_erm_train | 15 | 14 | 0.9770 | 0.913 0.948 0.956 0.890 0.945 0.957 0.966 0.926 0.893 0.944 0.965 0.970 0.972 0.975 0.977 |
| rdloc_pnu_spatial_loc_11_erm_train | 15 | 5 | 0.9803 | 0.893 0.940 0.928 0.659 0.975 0.980 0.971 0.973 0.810 0.977 0.976 0.971 0.974 0.973 0.978 |
| rdloc_pnu_spatial_loc_11_slvr_spectral_db_train | 15 | 4 | 0.9279 | 0.928 0.927 0.925 0.926 0.928 0.912 0.905 0.884 0.914 0.908 0.876 0.903 0.899 0.884 0.844 |
| rdloc_pnu_spatial_loc_11_slvr_spectral_then_spatial_db_train | 15 | 10 | 0.9003 | 0.713 0.690 0.699 0.584 0.594 0.599 0.559 0.807 0.845 0.649 0.900 0.788 0.772 0.792 0.791 |
| rdloc_pnu_spatial_loc_11_slvr_spectral_then_spatial_erm_train | 15 | 14 | 0.9740 | 0.957 0.948 0.886 0.964 0.961 0.741 0.965 0.965 0.944 0.967 0.937 0.959 0.968 0.971 0.974 |
| rdloc_pnu_spatial_loc_12_erm_train | 15 | 11 | 0.9748 | 0.932 0.966 0.958 0.970 0.972 0.914 0.957 0.969 0.972 0.966 0.927 0.975 0.971 0.973 0.972 |
| rdloc_pnu_spatial_loc_12_slvr_spectral_db_train | 15 | 1 | 0.9244 | 0.914 0.924 0.918 0.920 0.317 0.918 0.798 0.777 0.791 0.809 0.773 0.798 0.788 0.790 0.798 |
| rdloc_pnu_spatial_loc_12_slvr_spectral_then_spatial_db_train | 15 | 0 | 0.8504 | 0.850 0.508 0.433 0.662 0.576 0.624 0.735 0.422 0.509 0.541 0.559 0.576 0.572 0.589 0.591 |
| rdloc_pnu_spatial_loc_12_slvr_spectral_then_spatial_erm_train | 15 | 11 | 0.9724 | 0.585 0.635 0.885 0.946 0.964 0.953 0.942 0.965 0.971 0.972 0.972 0.972 0.972 0.972 0.972 |

Machine 3's runs (A49 configuration; per-epoch logs were not committed and are lost with machine 3; selected value from their best.pth via the committed gate files):

| setting | method | seed | selected clean-val AUROC |
|---|---|---|---|
| pnu_spatial | ERM | 10 | 0.9719 |
| pnu_spatial | ERM | 11 | 0.9821 |
| pnu_spatial | ERM | 12 | 0.9832 |
| pnu_spatial | SLVR (Spatial) | 10 | 0.9693 |
| pnu_spatial | SLVR (Spatial) | 11 | 0.9652 |
| pnu_spatial | SLVR (Spatial) | 12 | 0.9758 |
| pnu_spatial | SLVR (Spectral) | 10 | 0.9770 |
| pnu_spatial | SLVR (Spectral) | 11 | 0.9723 |
| pnu_spatial | SLVR (Spectral) | 12 | 0.9743 |
| pnu_spatial | SLVR (Both) | 10 | 0.9819 |
| pnu_spatial | SLVR (Both) | 11 | 0.9806 |
| pnu_spatial | SLVR (Both) | 12 | 0.9783 |
| pnu_spectral | ERM | 10 | 0.9661 |
| pnu_spectral | ERM | 11 | 0.9705 |
| pnu_spectral | ERM | 12 | 0.9662 |
| pnu_spectral | SLVR (Spatial) | 10 | 0.9743 |
| pnu_spectral | SLVR (Spatial) | 11 | 0.9750 |
| pnu_spectral | SLVR (Spatial) | 12 | 0.9667 |
| pnu_spectral | SLVR (Spectral) | 10 | 0.9666 |
| pnu_spectral | SLVR (Spectral) | 11 | 0.9621 |
| pnu_spectral | SLVR (Spectral) | 12 | 0.9634 |
| pnu_spectral | SLVR (Both) | 10 | 0.9605 |
| pnu_spectral | SLVR (Both) | 11 | 0.9748 |

## 5. Renders vs their loader (A51 re-verification)

Every image of fit / val / test_counter for pnu_spatial, pnu_spectral, pnu_both, pnu_spatial_loc (23424 images): max |difference| of the network input = 0.0.

## Limitations

- **Machine 3's per-epoch logs are missing.** The per-epoch clean-validation AUROC of machine 3's runs (A49 configuration: pnu_spatial, all four methods × seeds 10-12; pnu_spectral ERM, Spatial, Spectral × seeds 10-12 and Both × seeds 10-11) cannot be reported: their logs (`logs_machine3/`) were never committed and were lost when machine 3 was destroyed. Only each run's selected value (best clean-validation AUROC, from best.pth via the committed gate files) survives, so A57 item 2's per-epoch curve and selected epoch are given for machine 5's runs only (author's decision 2026-12-01: recorded as a limitation).
- Machine 3's debiasers were not kept either, so the debiaser diagnostics (section 1) cover the debiasers trained on machine 5 only.
- Released-defaults pnu_spatial shows a large seed sensitivity (SLVR (Spatial) 0.776 / 0.041 / 0.010 at selected clean-validation AUROC 0.986 / 0.980 / 0.980); reported as is, no exploratory follow-up (author's decision 2026-12-01).
