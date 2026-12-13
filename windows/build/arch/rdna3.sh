# RDNA3 (RX 7000, gfx11): FP16 cooperative-matrix path, wave32. The network in windows/shaders/rdna3/.
# Only the shader paths live here: the host is one binary built with the defines in rdna4.sh, and the
# rdna3 shaders carry the same shader-constants.txt except weight_layout 0 and fp16_weights 1.
# Built by `python3 windows/build/build_network.py rdna3` from windows/shaders/rdna3/pipelines.json.
NR_GPU_ARCH=rdna3
NR_PRODUCT_SPV=build/windows/rdna3/network
