import os
import cv2
import base64

from flask import Flask, render_template, request, jsonify

from deHaze import deHaze

# 创建 Flask 实例
app = Flask(__name__)

# 设置上传文件夹路径
UPLOAD_FOLDER = 'uploads'

# 如果UPLOAD_FOLDER 不存在，则创建
# if not os.path.exists(UPLOAD_FOLDER):
#     os.makedirs(UPLOAD_FOLDER)

# 将 UPLOAD_FOLDER 配置到 Flask 应用中
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# -----------------------------------------------

# 设置处理后图像保存的文件夹路径
PROCESSED_FOLDER = 'processed'
# 将 PROCESSED_FOLDER 配置到 Flask 应用中
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER


# 路由装饰器，将根 URL 映射到 index 函数
@app.route('/')
def index():
    return render_template('index.html')  # 渲染并返回 index.html 页面


# 处理页面
@app.route('/system')
def system():
    return render_template('system.html')


# -------------------------------------------------------------------------


# 路由处理图像上传与检测
@app.route('/detect', methods=['POST'])
def detect():
    # 图像接收判断
    if 'image' not in request.files:
        return jsonify({'status': 'error', 'message': '上传的文件不是图片格式'}), 400

    image_file = request.files['image']

    if image_file:
        # 获取文件名
        filename = image_file.filename
        # 创建保存文件的完整路径
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        # 保存上传的图像文件
        image_file.save(filepath)

        # 调用process_image方法
        processed_image_base64 = process_image(filepath)

        # 返回处理后的图像的 Base64 字符串
        return jsonify({'status': 'success', 'processed_image_base64': processed_image_base64})


# --------------------------------------------------------------------------------------------------

# 图像接收函数
def process_image(image_path):
    # 读取图像
    img = cv2.imread(image_path)

    # 如果图像为空，返回错误
    if img is None:
        return jsonify({'status': 'error', 'message': '无效的图像文件'}), 400

    # 调用图像处理的自定义函数(输入RGB图像要求值的范围在[0,1]，数值更稳定，避免某些计算中的溢出或精度损失问题)
    result_image = deHaze(img / 255.0, bGamma=True) * 255

    # 生成处理后图像的文件名
    processed_image_filename = "processed_" + os.path.basename(image_path)
    # 生成处理后图像在processed目录下的保存路径
    processed_image_path = os.path.join(app.config['PROCESSED_FOLDER'], processed_image_filename)

    # 保存处理后的图像到指定的路径
    cv2.imwrite(processed_image_path, result_image)

    # 将处理后的图像转换为Base64字符串
    with open(processed_image_path, "rb") as image_file:
        processed_image_base64 = base64.b64encode(image_file.read()).decode('utf - 8')

    return processed_image_base64


"""
Base64 是一种基于 64 个可打印字符来表示二进制数据的编码方式。
原理:
1.将每 3 个字节（24 位）的数据块划分为 4 组，每组 6 位。
2.因为 6 位二进制数可以表示 0 - 63 这 64 个数字，所以可以用 64 个可打印字符（通常是 A - Z、a - z、0 - 9、+、/）来表示这些数字组合。

例如:
1.假设我们有 3 个字节的数据（二进制表示为：11010100 10101010 01111000）
2.将其划分为 4 组 6 位的二进制数：110101、001010、101001、111000, 对应的十进制数分别为 53、10、41、56。
3.在 Base64 编码表中，这 4 个数字分别对应的字符可能是 “1”、“K”、“p”、“4”（具体字符取决于编码表）
4.所以这 3 个字节的数据编码后的 Base64 字符串就是 “1Kp4”。
5.但是，在实际的图像二进制数据中，数据长度可能不是 3 的倍数。
6.对于这种情况，Base64 编码会在末尾添加 “=” 来进行填充，以保证编码的正确性
"""
