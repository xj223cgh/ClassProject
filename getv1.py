import numpy as np

from guidedfilter import guidedfilter
from minfiltergray import minfiltergray


def getv1(m, r, eps, w, maxv1):
    """
    计算大气遮罩图像V1和光照值A的函数
    :param m: 输入的RGB图像，值范围在[0, 1]
    :param r: 引导滤波的窗口半径
    :param eps: 引导滤波的正则化参数
    :param w: 用于限制v1值范围的权重参数
    :param maxv1: v1值的上限
    :return: 大气遮罩图像v1和大气光照值A
    """
    # 计算暗通道图像，通过在RGB三个通道上取最小值得到
    v1 = np.min(m, 2)

    # 使用最小值滤波和引导滤波对暗通道图像进行优化
    v1 = guidedfilter(v1, minfiltergray(v1, 7), r, eps)

    # 设置直方图的 bins 数量
    bins = 2000

    # 计算暗通道图像v1的直方图
    ht = np.histogram(v1, bins)

    # 计算暗通道图像v1的累积分布函数
    d = np.cumsum(ht[0]) / float(v1.size)

    # 从直方图的 bins 数量开始递减，找到满足条件的阈值lmax
    for lmax in range(bins - 1, 0, -1):
        if d[lmax] <= 0.999:
            break

    # 根据找到的阈值lmax，计算大气光照值A
    # 取暗通道图像v1中大于等于阈值lmax的像素对应的原始RGB图像在三个通道上的平均值的最大值作为A
    A = np.mean(m, 2)[v1 >= ht[1][lmax]].max()

    # 对大气遮罩图像v1的值范围进行限制，防止其值过大
    v1 = np.minimum(v1 * w, maxv1)

    return v1, A
