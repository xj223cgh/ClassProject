import numpy as np

from getv1 import getv1


def deHaze(m, r=81, eps=0.001, w=0.95, maxv1=0.80, bGamma=False):
    """
    图像去雾函数
    :param m: 输入的有雾RGB图像，值范围在[0, 1]
    :param r: 引导滤波的窗口半径，默认为81
    :param eps: 引导滤波的正则化参数，默认为0.001
    :param w: 用于限制v1值范围的权重参数，默认为0.95
    :param maxv1: v1值的上限，默认为0.80
    :param bGamma: 是否进行伽马校正的标志，默认为False
    :return: 去雾后的图像
    """
    Y = np.zeros(m.shape)

    # 计算大气遮罩图像v1和大气光照值A
    v1, A = getv1(m, r, eps, w, maxv1)

    # 对每个颜色通道进行颜色校正，根据去雾公式还原图像颜色
    for k in range(3):
        Y[:, :, k] = (m[:, :, k] - v1) / (1 - v1 / A)

    # 将图像像素值限制在[0, 1]范围内，防止出现异常值
    Y = np.clip(Y, 0, 1)

    if bGamma:
        # 如果需要进行伽马校正，根据给定公式对图像进行伽马校正
        Y = Y ** (np.log(0.5) / np.log(Y.mean()))

    return Y
