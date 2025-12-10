# -*- coding: UTF-8 -*- 
import pycnnl
import time
import numpy as np
import os
import scipy.io

class VGG19(object):
    def __init__(self):
        """初始化VGG19网络结构
        创建CNN网络实例，初始化量化参数列表"""
        self.net = pycnnl.CnnlNet()  # 创建CNN网络实例
        self.input_quant_params = []  # 输入量化参数
        self.filter_quant_params = []  # 滤波器量化参数

    def build_model(self, param_path='../../imagenet-vgg-verydeep-19.mat'):
        """构建VGG19网络结构
        Args:
            param_path: 预训练权重文件路径
        """
        self.param_path = param_path

       
        # TODO: 使用net的createXXXLayer接口搭建VGG19网络
        # creating layers
        self.net.setInputShape(1, 3, 224, 224)
        # conv1_1
        input_shape1=pycnnl.IntVector(4)
        input_shape1[0]=1
        input_shape1[1]=3
        input_shape1[2]=224
        input_shape1[3]=224
        # 示例注释单个卷积层的创建（其他层类似）
        self.net.createConvLayer('conv1_1', input_shape1,64, 3, 1, 1, 1)
        # 参数说明：
        # 层名称 | 输入形状 | 输出通道数 | 卷积核尺寸 | stride | padding | dilation

    def load_model(self):
        """加载预训练模型参数
        从.mat文件加载参数并转换维度适配当前网络"""
        # loading params ... 
        print('Loading parameters from file ' + self.param_path)
        params = scipy.io.loadmat(self.param_path)
        self.image_mean = params['normalization'][0][0][0]
        self.image_mean = np.mean(self.image_mean, axis=(0, 1))
        
        count = 0
        for idx in range(self.net.size()):
            if 'conv' in self.net.getLayerName(idx):
                weight, bias = params['layers'][0][idx][0][0][0][0]
                # TODO：调整权重形状
                # matconvnet: weights dim [height, width, in_channel, out_channel]
                # ours: weights dim [out_channel, height, width,in_channel]
                # 将权重从[h, w, in_ch, out_ch]转换为[out_ch, h, w, in_ch]格式
        weight = np.transpose(weight, [3, 0, 1, 2]).flatten().astype(np.float)
        # 将权重从[h, w, in_ch, out_ch]转换为[out_ch, h, w, in_ch]格式

    def load_image(self, image_dir):
        """加载并预处理图像
        Args:
            image_dir: 图像文件路径
        处理流程：读取→缩放→归一化→格式转换→设置网络输入"""
        # loading image
        self.image = image_dir
        image_mean = np.array([123.68, 116.779, 103.939])
        print('Loading and preprocessing image from ' + image_dir)
        input_image = scipy.misc.imread(image_dir)
        input_image = scipy.misc.imresize(input_image,[224,224,3])
        input_image = np.array(input_image).astype(np.float32)
        input_image -= image_mean
        input_image = np.reshape(input_image, [1]+list(input_image.shape))
        # input dim [N, height, width, channel] 2
        # TODO：调整输入数据
        input_image -= image_mean  # 减去ImageNet均值
        input_data = input_image.flatten().astype(np.float)  # 展平为一维数组

    def get_top5(self, label):
        """执行推理并获取Top5预测结果
        Args:
            label: 真实标签
        Returns:
            (是否命中Top1, 是否命中Top5)
        """
        start = time.time()
        self.forward()
        end = time.time()

        result = self.net.getOutputData()

        # loading labels
        labels = []
        with open('../synset_words.txt', 'r') as f:
            labels = f.readlines()

        # print results
        top1 = False
        top5 = False
        print('------ Top 5 of ' + self.image + ' ------')
        prob = sorted(list(result), reverse=True)[:6]
        if result.index(prob[0]) == label:
            top1 = True
        for i in range(5):
            top = prob[i]
            idx = result.index(top)
            if idx == label:
                top5 = True
            print('%f - '%top + labels[idx].strip())

        print('inference time: %f'%(end - start))
        return top1,top5
    
    def evaluate(self, file_list):
        """评估模型在数据集上的表现
        Args:
            file_list: 包含图像路径和标签的文件路径
        计算Top1和Top5准确率"""
        top1_num = 0
        top5_num = 0
        total_num = 0

        start = time.time()
        with open(file_list, 'r') as f:
            file_list = f.readlines()
            total_num = len(file_list)
            for line in file_list:
                image = line.split()[0].strip()
                label = int(line.split()[1].strip())
                vgg.load_image(image)
                top1,top5 = vgg.get_top5(label)
                if top1 :
                    top1_num += 1
                if top5 :
                    top5_num += 1
        end = time.time()

        print('Global accuracy : ')
        print('accuracy1: %f (%d/%d) '%(float(top1_num)/float(total_num), top1_num, total_num))
        print('accuracy5: %f (%d/%d) '%(float(top5_num)/float(total_num), top5_num, total_num))
        print('Total execution time: %f'%(end - start))


if __name__ == '__main__':
    vgg = VGG19()
    vgg.build_model()
    vgg.load_model()
    vgg.evaluate('../file_list')
