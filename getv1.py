import numpy as np

from guidedfilter import guidedfilter
from minfiltergray import minfiltergray


def getv1(m, r, eps, w, maxv1):
    """
    计算大气遮罩图像v1和大气光照值A的函数
    :参数 m: 输入的RGB图像，值范围在[0, 1]
    :参数 r: 引导滤波的窗口半径，通常选择较小的值（比如5或7），控制滤波的范围
    :参数 eps: 引导滤波的正则化参数，控制平滑的程度，较小的值会使得滤波更加平滑，较大的值则会保持更多的细节
    :参数 w: 用于限制v1值范围的权重参数，缩放因子
    :参数 maxv1: v1值的上限，确保像素值不会过大，有助于算法的收敛性和可解释性
    :return: 大气遮罩图像v1和大气光照值A
    """
    # 暗通道先验理论指出：对于非天空区域的无雾图像J(x)的暗通道趋于０
    # 暗通道最亮的区域为雾气最浓的地方，雾最浓地方的颜色被作为大气光的估计值
    # 计算暗通道图像（RGB三个通道上取最小值，作为该像素点在暗通道图像中的值）
    v1 = np.min(m, 2)

    # 最小值滤波暗通道计算，引导滤波平滑处理，保持边缘信息，雾化自然
    v1 = guidedfilter(v1, minfiltergray(v1, 7), r, eps)

    # 直方图 bins 值 (会影响到阈值lmax的确定)
    # bins = 3000
    bins = 2000

    # 计算直方图数据ht
    ht = np.histogram(v1, bins)

    # 计算暗通道图像v1的累积分布函数，累计频数除以图像总像素数。  ht[0]是bin的频数，ht[1]是每个bin的左边界，ht[2]是每个bin的右边界
    # cumsum:累计求和
    d = np.cumsum(ht[0]) / float(v1.size)

    # 从直方图最后的 bins 开始递减，找到满足条件的阈值lmax(最大bin索引)
    for lmax in range(bins - 1, 0, -1):
        if d[lmax] <= 0.999:
            break

    # 取暗通道图像v1中 >= 阈值lmax的像素, 对应的原始RGB图像在三个通道上的平均值的最大值作为A
    # np.mean()取平均值
    # max()取最大值
    # V1 大于等于 ht[1][lmax] 的像素点
    A = np.mean(m, 2)[v1 >= ht[1][lmax]].max()

    # 调整系数（w）是为了避免图像值过大，防止大气遮罩模型在某些情况下由于过高的数值影响结果
    # 设定一个上限值（maxv1）是图像处理中的常见做法，尤其是在处理大气散射模型或其他需要物理意义的应用时
    v1 = np.minimum(v1 * w, maxv1)

    return v1, A
