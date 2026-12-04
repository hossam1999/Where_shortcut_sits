| arm                |   seed | flags_used                        |   test_macro_f1 |   test_accuracy | mode      |    C |   val_macro_f1 | C_edge   |
|:-------------------|-------:|:----------------------------------|----------------:|----------------:|:----------|-----:|---------------:|:---------|
| b_dino518_mask_cmc |      0 | dark_corner,hair,gel_bubble,ruler |        0.70136  |        0.791812 | per_class |  0.1 |       0.702195 | nan      |
| c_umte             |      0 | dark_corner,hair,gel_bubble,ruler |        0.688896 |        0.792312 | none      |  0.1 |       0.696762 | nan      |
| mask_alone_dino518 |      0 | dark_corner,hair,gel_bubble,ruler |        0.669149 |        0.795307 | none      |  1   |       0.678897 | nan      |
| erm_dino518        |      0 | dark_corner,hair,gel_bubble,ruler |        0.705332 |        0.807788 | none      |  1   |       0.704513 | nan      |
| d_effb0_mask_cmc   |   1234 | dark_corner,hair,gel_bubble,ruler |        0.66382  |        0.829256 | pooled    |  0.1 |       0.797977 | nan      |
| a_biigma_mask_cmc  |      0 | dark_corner,hair,gel_bubble,ruler |        0.705493 |        0.809785 | pooled    |  0.1 |       0.929197 | nan      |
| a_biigma_mask_cmc  |      1 | dark_corner,hair,gel_bubble,ruler |        0.714157 |        0.81977  | pooled    | 10   |       0.91799  | highest  |
| a_biigma_mask_cmc  |      2 | dark_corner,hair,gel_bubble,ruler |        0.696803 |        0.807289 | pooled    |  1   |       0.917208 | nan      |
| a_biigma_mask_cmc  |      3 | dark_corner,hair,gel_bubble,ruler |        0.71323  |        0.818273 | pooled    | 10   |       0.925563 | highest  |
| a_biigma_mask_cmc  |      4 | dark_corner,hair,gel_bubble,ruler |        0.709309 |        0.821767 | pooled    | 10   |       0.924487 | highest  |

## Artifact-stratified (secondary, descriptive)

|                                  |   a_biigma_mask_cmc |   b_dino518_mask_cmc |   baseline |   biigma |   c_umte |   d_effb0_mask_cmc |   erm_dino518 |   mask_alone_dino518 |
|:---------------------------------|--------------------:|---------------------:|-----------:|---------:|---------:|-------------------:|--------------:|---------------------:|
| ('dark_corner', 'with', 324)     |              0.617  |               0.5915 |     0.7113 |   0.6902 |   0.6189 |             0.6261 |        0.6035 |               0.568  |
| ('dark_corner', 'without', 1484) |              0.5863 |               0.5615 |     0.6495 |   0.6449 |   0.5436 |             0.5525 |        0.5575 |               0.5342 |
| ('gel_bubble', 'with', 369)      |              0.5881 |               0.5818 |     0.6596 |   0.6316 |   0.5434 |             0.5143 |        0.5555 |               0.5089 |
| ('gel_bubble', 'without', 1439)  |              0.6007 |               0.562  |     0.6665 |   0.6667 |   0.5681 |             0.5947 |        0.5756 |               0.5582 |
| ('hair', 'with', 917)            |              0.6035 |               0.5668 |     0.6554 |   0.6522 |   0.5596 |             0.5727 |        0.5739 |               0.5455 |
| ('hair', 'without', 891)         |              0.5909 |               0.5714 |     0.6766 |   0.6642 |   0.5651 |             0.5836 |        0.5742 |               0.54   |
| ('ruler', 'with', 128)           |              0.5432 |               0.504  |     0.58   |   0.5668 |   0.5537 |             0.3753 |        0.3786 |               0.4692 |
| ('ruler', 'without', 1680)       |              0.5979 |               0.5635 |     0.6669 |   0.661  |   0.555  |             0.5961 |        0.5852 |               0.5455 |
