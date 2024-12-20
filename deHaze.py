import numpy as np

from getv1 import getv1


def deHaze(m, r=81, eps=0.001, w=0.95, maxv1=0.80, bGamma=False):
    """
    图像去雾函数
    :参数 m: 输入的有雾的RGB图像，值范围在[0, 1]
    :参数 r: 引导滤波的窗口半径，默认为81
    :参数 eps: 引导滤波的正则化参数，默认为0.001
    :参数 w: 用于限制v1值范围的权重参数，默认为0.95
    :参数 maxv1: v1值的上限，默认为0.80
    :参数 bGamma: 是否进行伽马校正的标志，默认为False
    :return: 去雾后的图像
    """
    # 创建全0的数组Y, 存储去雾后的图像数据
    Y = np.zeros(m.shape)

    # 计算得到大气遮罩图像v1和大气光照值A
    v1, A = getv1(m, r, eps, w, maxv1)

    # 对每个颜色通道(第k个颜色通道)进行颜色校正，根据去雾公式还原图像颜色
    for k in range(3):
        # 将输入有雾图像 m 的第 k 个颜色通道的每个像素值减去大气遮罩图像 v1 对应的像素值
        # 令透射率t = (1 - v1 / A)
        Y[:, :, k] = (m[:, :, k] - v1) / (1 - v1 / A)

    # 像素值限制在[0, 1]，防止出现异常值
    Y = np.clip(Y, 0, 1)

    if bGamma:
        # 伽马校正 (非线性的变换): 调整图像的亮度、对比度等视觉效果
        # Y = Y ** (np.log(0.4) / np.log(Y.mean()))
        Y = Y ** (np.log(0.2) / np.log(Y.mean()))

    return Y
