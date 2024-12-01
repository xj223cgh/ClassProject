import cv2


def guidedfilter(i, p, r, eps):
    """
    引导滤波函数
    :param i: 引导图像，通常为与待处理图像相关的另一幅图像，用于提供边缘等信息引导滤波过程
    :param p: 待滤波的图像
    :param r: 滤波窗口半径
    :param eps: 正则化参数，用于控制平滑程度，防止分母为零等情况
    :return: 经过引导滤波处理后的图像
    """
    height, width = i.shape

    # 对引导图像i进行均值滤波
    m_i = cv2.boxFilter(i, -1, (r, r))

    # 对待滤波图像p进行均值滤波
    m_p = cv2.boxFilter(p, -1, (r, r))

    # 对i与p的乘积进行均值滤波
    m_ip = cv2.boxFilter(i * p, -1, (r, r))

    # 计算协方差cov_ip，它反映了i和p之间的相关性
    cov_ip = m_ip - m_i * m_p

    # 对i的平方进行均值滤波
    m_ii = cv2.boxFilter(i * i, -1, (r, r))

    # 计算方差var_i，它反映了I自身的变化程度
    var_i = m_ii - m_i * m_i

    # 计算线性系数a，它表示引导图像I对待滤波图像p的影响程度
    a = cov_ip / (var_i + eps)

    # 计算偏移量b，它是在考虑了a和均值滤波结果后的调整量
    b = m_p - a * m_i

    # 对系数a进行均值滤波
    m_a = cv2.boxFilter(a, -1, (r, r))

    # 对偏移量b进行均值滤波
    m_b = cv2.boxFilter(b, -1, (r, r))

    # 根据滤波后的系数a和b，以及引导图像i，得到最终的滤波结果
    return m_a * i + m_b
