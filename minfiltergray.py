import cv2
import numpy as np


def minfiltergray(src, r=7):
    """
    最小值滤波（计算量最大）
    :param src: 输入的图像（通常为灰度图或单通道图像数据）
    :param r: 滤波器半径，默认为7
    :return: 经过处理后的图像
    """
    if r <= 0:  # 如果 r 小于等于 0，意味着不需要进行滤波操作
        return src

    # h, w = src.shape[:2]
    I = src.copy()  # 这里添加.copy()，避免直接修改原始输入图像

    # 处理行方向的最小值 通过 np.minimum 函数结合数组堆叠操作来在行方向上获取每个像素点及其相邻像素中的最小值。
    temp1 = np.minimum(I, np.vstack((I[1:], I[-1])))  # 将原图像 I 与一个垂直堆叠后的图像进行逐元素的最小值比较
    temp2 = np.minimum(temp1, np.vstack((I[0], I[:-1])))  # 将 temp1 再与另一个垂直堆叠后的图像进行最小值比较
    res = temp2
    # 经过这两步操作，res 中就存储了在行方向上考虑了上下相邻像素后的最小值结果。

    # 处理列方向的最小值 与上述处理行方向的最小值类似，不过是在列方向上进行处理
    temp3 = np.minimum(res, np.hstack((res[:, 1:], res[:, -1].reshape(-1, 1))))
    temp4 = np.minimum(temp3, np.hstack((res[:, 0].reshape(-1, 1), res[:, :-1])))
    res = temp4

    # 递归调用 minfiltergray(res, r - 1)，通过不断缩小滤波器半径进行多次最小值滤波，每次都在前一次处理后的结果基础上进一步寻找更小的局部最小值
    return minfiltergray(res, r - 1)

    # 自定义的腐蚀函数
    # return custom_erode(src, r)
    # 使用OpenCV的腐蚀函数cv2.erode实现最小值滤波，更加高效
    # return cv2.erode(src, np.ones((2 * r + 1, 2 * r + 1)))


# -----------------------------------------------------------------------------------------

# 自定义腐蚀函数
def custom_erode(src, r):
    """
    腐蚀函数
    :参数 src: 输入图像，可以是灰度图或彩色图
    :参数 r: 腐蚀操作的半径，用于确定腐蚀核的大小
    :return: 腐蚀后的图像
    """
    kernel_size = 2 * r + 1  # 确定腐蚀核的大小
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)  # 创建对应的数组 kernel 表示腐蚀核

    height, width = src.shape[:2]  # 获取输入图像 src 的高度和宽度

    # 判断输入图像为灰度图像还是彩色图像，方便后续对其进行不同操作和处理，两个数组，一个用来储存灰度图像腐蚀后的图像，另一个储存彩色图像的
    if len(src.shape) == 3:
        channels = src.shape[2]
        result = np.zeros_like(src)
    else:
        channels = 1
        result = np.zeros((height, width), dtype=src.dtype)

    # 通过嵌套的 for 循环遍历图像中除了边界区域的每个像素点。对于每个像素点，获取以该像素为中心、大小为2* kernel_size 的邻域，
    # 然后将这个邻域与腐蚀核kernel对应元素相乘，，最后取这个乘积结果的最小值作为该像素点经过腐蚀后的结果储存
    for i in range(r, height - r):
        for j in range(r, width - r):
            if channels == 1:
                neighborhood = src[i - r:i + r + 1, j - r:j + r + 1]
                result[i, j] = np.min(neighborhood * kernel)
            else:
                for k in 0, channels:
                    neighborhood = src[i - r:i + r + 1, j - r:j + r + 1, k]
                    result[i, j, k] = np.min(neighborhood * kernel)

    return result
