# The 3-scene run, twice from scratch on separate machines

Run A: Modal container 1 (`results/smoke-3`)  
Run B: Modal container 2, empty cache (`repro/results/smoke-3`)

Both runs start from empty cache and result folders on separate machines, with the same commit and the same package versions. Rows are matched by key (image and position, or method and detector), not by order.

## Summary

| Set | tracks | fixed tracks with the same F1 | learned tracks identical | max F1 diff, learned | max error diff (px), learned |
|---|---|---|---|---|---|
| ladder | 36 | 21 / 21 | 0 / 15 | 0.0018 | 0.0071 |
| experimental | 36 | 21 / 21 | 0 / 15 | 0.0053 | 0.0131 |
| wei | 36 | 21 / 21 | 0 / 15 | 0.0007 | 0.0066 |

**Fixed tracks** (no network trained in the run: raw, classical enhancers, detectors v1/v2, the published ParticleLocSeg network) give exactly the same F1 and failure rate; with BM3D the position error differs by less than 0.001 px (floating-point noise in its transforms). **Learned tracks** use networks trained on the GPU in the run (supervised U-Net, Noise2Void U-Net, heatmap U-Net ensemble). Their seeds are fixed, but GPU convolution kernels do not guarantee the same order of floating-point additions, so these networks differ slightly from run to run. Confidences depend on them through the agreement between enhancers.

## ladder

| Track | F1 A | F1 B | F1 diff | error diff (px) | result |
|---|---|---|---|---|---|
| bm3d + heat (learned) | 0.9956 | 0.9958 | 0.0003 | 0.0021 | no |
| bm3d + plseg | 0.9992 | 0.9992 | 0.0000 | 4.2e-05 | same F1 |
| bm3d + v1 | 0.9512 | 0.9512 | 0.0000 | 1.2e-09 | same F1 |
| bm3d + v2 | 0.8335 | 0.8335 | 0.0000 | 2.8e-10 | same F1 |
| gauss + heat (learned) | 0.9945 | 0.9945 | 0.0000 | 0.0026 | no |
| gauss + plseg | 0.9913 | 0.9913 | 0.0000 | 0 | yes |
| gauss + v1 | 0.9727 | 0.9727 | 0.0000 | 0 | yes |
| gauss + v2 | 0.8346 | 0.8346 | 0.0000 | 0 | yes |
| median + heat (learned) | 0.9883 | 0.9898 | 0.0016 | 0.0029 | no |
| median + plseg | 0.9892 | 0.9892 | 0.0000 | 0 | yes |
| median + v1 | 0.9366 | 0.9366 | 0.0000 | 0 | yes |
| median + v2 | 0.8363 | 0.8363 | 0.0000 | 0 | yes |
| nlm + heat (learned) | 0.9932 | 0.9938 | 0.0005 | 0.002 | no |
| nlm + plseg | 0.9992 | 0.9992 | 0.0000 | 0 | yes |
| nlm + v1 | 0.9214 | 0.9214 | 0.0000 | 0 | yes |
| nlm + v2 | 0.8292 | 0.8292 | 0.0000 | 0 | yes |
| raw + heat (learned) | 0.9933 | 0.9951 | 0.0018 | 0.0025 | no |
| raw + plseg | 0.9987 | 0.9987 | 0.0000 | 0 | yes |
| raw + v1 | 0.8127 | 0.8127 | 0.0000 | 0 | yes |
| raw + v2 | 0.8072 | 0.8072 | 0.0000 | 0 | yes |
| tv + heat (learned) | 0.9938 | 0.9943 | 0.0005 | 0.0014 | no |
| tv + plseg | 0.9987 | 0.9987 | 0.0000 | 0 | yes |
| tv + v1 | 0.9159 | 0.9159 | 0.0000 | 0 | yes |
| tv + v2 | 0.8254 | 0.8254 | 0.0000 | 0 | yes |
| unet_n2v + heat (learned) | 0.9870 | 0.9883 | 0.0013 | 0.0014 | no |
| unet_n2v + plseg (learned) | 0.9946 | 0.9951 | 0.0005 | 0.00025 | no |
| unet_n2v + v1 (learned) | 0.9652 | 0.9641 | 0.0011 | 0.0071 | no |
| unet_n2v + v2 (learned) | 0.8256 | 0.8245 | 0.0011 | 0.0032 | no |
| unet_sbd + heat (learned) | 0.9859 | 0.9861 | 0.0003 | 0.0019 | no |
| unet_sbd + plseg (learned) | 0.9954 | 0.9954 | 0.0000 | 0.00024 | same F1 |
| unet_sbd + v1 (learned) | 0.9736 | 0.9736 | 0.0000 | 0.00049 | same F1 |
| unet_sbd + v2 (learned) | 0.8294 | 0.8297 | 0.0004 | 0.00056 | no |
| wavelet + heat (learned) | 0.9802 | 0.9813 | 0.0011 | 0.0041 | no |
| wavelet + plseg | 0.9796 | 0.9796 | 0.0000 | 0 | yes |
| wavelet + v1 | 0.9175 | 0.9175 | 0.0000 | 0 | yes |
| wavelet + v2 | 0.8101 | 0.8101 | 0.0000 | 0 | yes |

Official prediction files, matched by (image, x, y):

| Track | columns A | columns B | positions not in both | max diff column confidence | max diff image confidence |
|---|---|---|---|---|---|
| gauss+v1 | 1872 | 1872 | 0 | 0.2422 | 0.0000 |
| raw+heat | 1920 | 1925 | 3833 | 0.0097 | 0.0062 |
| raw+plseg | 1933 | 1933 | 0 | 0.4029 | 0.0000 |
| raw+v1 | 2510 | 2510 | 0 | 0.4013 | 0.0182 |

## experimental

| Track | F1 A | F1 B | F1 diff | error diff (px) | result |
|---|---|---|---|---|---|
| bm3d + heat (learned) | 0.9567 | 0.9589 | 0.0022 | 0.00064 | no |
| bm3d + plseg | 0.9714 | 0.9714 | 0.0000 | 3.5e-06 | same F1 |
| bm3d + v1 | 0.9485 | 0.9485 | 0.0000 | 1e-08 | same F1 |
| bm3d + v2 | 0.8500 | 0.8500 | 0.0000 | 3.1e-09 | same F1 |
| gauss + heat (learned) | 0.9444 | 0.9444 | 0.0000 | 0.0038 | no |
| gauss + plseg | 0.9714 | 0.9714 | 0.0000 | 0 | yes |
| gauss + v1 | 0.9436 | 0.9436 | 0.0000 | 0 | yes |
| gauss + v2 | 0.8405 | 0.8405 | 0.0000 | 0 | yes |
| median + heat (learned) | 0.9493 | 0.9469 | 0.0024 | 0.0087 | no |
| median + plseg | 0.9714 | 0.9714 | 0.0000 | 0 | yes |
| median + v1 | 0.9459 | 0.9459 | 0.0000 | 0 | yes |
| median + v2 | 0.8376 | 0.8376 | 0.0000 | 0 | yes |
| nlm + heat (learned) | 0.9567 | 0.9589 | 0.0022 | 0.0013 | no |
| nlm + plseg | 0.9714 | 0.9714 | 0.0000 | 0 | yes |
| nlm + v1 | 0.9485 | 0.9485 | 0.0000 | 0 | yes |
| nlm + v2 | 0.8500 | 0.8500 | 0.0000 | 0 | yes |
| raw + heat (learned) | 0.9567 | 0.9589 | 0.0022 | 0.00062 | no |
| raw + plseg | 0.9714 | 0.9714 | 0.0000 | 0 | yes |
| raw + v1 | 0.9509 | 0.9509 | 0.0000 | 0 | yes |
| raw + v2 | 0.8500 | 0.8500 | 0.0000 | 0 | yes |
| tv + heat (learned) | 0.8986 | 0.8932 | 0.0053 | 0.00079 | no |
| tv + plseg | 0.9689 | 0.9689 | 0.0000 | 0 | yes |
| tv + v1 | 0.9009 | 0.9009 | 0.0000 | 0 | yes |
| tv + v2 | 0.7947 | 0.7947 | 0.0000 | 0 | yes |
| unet_n2v + heat (learned) | 0.9117 | 0.9117 | 0.0000 | 0.0021 | no |
| unet_n2v + plseg (learned) | 0.9710 | 0.9710 | 0.0000 | 0.0029 | no |
| unet_n2v + v1 (learned) | 0.9121 | 0.9121 | 0.0000 | 0.013 | no |
| unet_n2v + v2 (learned) | 0.8278 | 0.8278 | 0.0000 | 0.011 | no |
| unet_sbd + heat (learned) | 0.8851 | 0.8851 | 0.0000 | 0.0015 | no |
| unet_sbd + plseg (learned) | 0.9664 | 0.9664 | 0.0000 | 0.00049 | same F1 |
| unet_sbd + v1 (learned) | 0.8964 | 0.8990 | 0.0027 | 0.0012 | no |
| unet_sbd + v2 (learned) | 0.8308 | 0.8338 | 0.0030 | 0.0017 | no |
| wavelet + heat (learned) | 0.9567 | 0.9589 | 0.0022 | 0.00063 | no |
| wavelet + plseg | 0.9714 | 0.9714 | 0.0000 | 0 | yes |
| wavelet + v1 | 0.9485 | 0.9485 | 0.0000 | 0 | yes |
| wavelet + v2 | 0.8500 | 0.8500 | 0.0000 | 0 | yes |

Official prediction files, matched by (image, x, y):

| Track | columns A | columns B | positions not in both | max diff column confidence | max diff image confidence |
|---|---|---|---|---|---|
| gauss+v1 | 222 | 222 | 0 | 0.1574 | 0.0000 |
| raw+heat | 218 | 217 | 433 | 0.0008 | 0.0031 |
| raw+plseg | 234 | 234 | 0 | 0.0004 | 0.0000 |
| raw+v1 | 227 | 227 | 0 | 0.1574 | 0.0000 |

## wei

| Track | F1 A | F1 B | F1 diff | error diff (px) | result |
|---|---|---|---|---|---|
| bm3d + heat (learned) | 0.9583 | 0.9587 | 0.0004 | 0.0041 | no |
| bm3d + plseg | 0.9484 | 0.9484 | 0.0000 | 2.8e-05 | same F1 |
| bm3d + v1 | 0.9487 | 0.9487 | 0.0000 | 4.3e-09 | same F1 |
| bm3d + v2 | 0.9506 | 0.9506 | 0.0000 | 9.4e-10 | same F1 |
| gauss + heat (learned) | 0.9544 | 0.9544 | 0.0000 | 0.0066 | no |
| gauss + plseg | 0.9346 | 0.9346 | 0.0000 | 0 | yes |
| gauss + v1 | 0.9457 | 0.9457 | 0.0000 | 0 | yes |
| gauss + v2 | 0.9499 | 0.9499 | 0.0000 | 0 | yes |
| median + heat (learned) | 0.9539 | 0.9532 | 0.0007 | 0.0066 | no |
| median + plseg | 0.9292 | 0.9292 | 0.0000 | 0 | yes |
| median + v1 | 0.9298 | 0.9298 | 0.0000 | 0 | yes |
| median + v2 | 0.9482 | 0.9482 | 0.0000 | 0 | yes |
| nlm + heat (learned) | 0.9495 | 0.9487 | 0.0007 | 0.0018 | no |
| nlm + plseg | 0.9541 | 0.9541 | 0.0000 | 0 | yes |
| nlm + v1 | 0.9123 | 0.9123 | 0.0000 | 0 | yes |
| nlm + v2 | 0.9250 | 0.9250 | 0.0000 | 0 | yes |
| raw + heat (learned) | 0.9472 | 0.9479 | 0.0007 | 0.0045 | no |
| raw + plseg | 0.9487 | 0.9487 | 0.0000 | 0 | yes |
| raw + v1 | 0.8825 | 0.8825 | 0.0000 | 0 | yes |
| raw + v2 | 0.9190 | 0.9190 | 0.0000 | 0 | yes |
| tv + heat (learned) | 0.9546 | 0.9550 | 0.0003 | 0.005 | no |
| tv + plseg | 0.9488 | 0.9488 | 0.0000 | 0 | yes |
| tv + v1 | 0.9241 | 0.9241 | 0.0000 | 0 | yes |
| tv + v2 | 0.9332 | 0.9332 | 0.0000 | 0 | yes |
| unet_n2v + heat (learned) | 0.9602 | 0.9602 | 0.0000 | 0.006 | no |
| unet_n2v + plseg (learned) | 0.9349 | 0.9343 | 0.0006 | 0.0054 | no |
| unet_n2v + v1 (learned) | 0.9551 | 0.9544 | 0.0007 | 0.0064 | no |
| unet_n2v + v2 (learned) | 0.9625 | 0.9625 | 0.0000 | 0.0047 | no |
| unet_sbd + heat (learned) | 0.9612 | 0.9612 | 0.0000 | 0.0064 | no |
| unet_sbd + plseg (learned) | 0.9362 | 0.9362 | 0.0000 | 0.00027 | same F1 |
| unet_sbd + v1 (learned) | 0.9558 | 0.9558 | 0.0000 | 0.00017 | same F1 |
| unet_sbd + v2 (learned) | 0.9649 | 0.9649 | 0.0000 | 0.00079 | same F1 |
| wavelet + heat (learned) | 0.9527 | 0.9531 | 0.0003 | 0.003 | no |
| wavelet + plseg | 0.9451 | 0.9451 | 0.0000 | 0 | yes |
| wavelet + v1 | 0.9124 | 0.9124 | 0.0000 | 0 | yes |
| wavelet + v2 | 0.9346 | 0.9346 | 0.0000 | 0 | yes |

Official prediction files, matched by (image, x, y):

| Track | columns A | columns B | positions not in both | max diff column confidence | max diff image confidence |
|---|---|---|---|---|---|
| gauss+v1 | 1503 | 1503 | 0 | 0.2816 | 0.0000 |
| raw+heat | 1490 | 1488 | 2970 | 0.0061 | 0.0062 |
| raw+plseg | 1496 | 1496 | 0 | 0.4029 | 0.0000 |
| raw+v1 | 1585 | 1585 | 0 | 0.3484 | 0.0193 |

