import numpy as np
import struct
import os
import time

def show_matrix(mat, name):
    #print(name + str(mat.shape) + ' mean %f, std %f' % (mat.mean(), mat.std()))
    pass

def show_time(time, name):
    #print(name + str(time))
    pass

class ConvolutionalLayer(object):
    def __init__(self, kernel_size, channel_in, channel_out, padding, stride):
        """卷积层初始化
        Args:
            kernel_size: 卷积核尺寸（整数）
            channel_in: 输入特征图的通道数 
            channel_out: 输出特征图的通道数（卷积核数量）
            padding: 填充大小（像素数）
            stride: 卷积步长
        """
        # 初始化卷积层超参数
        self.kernel_size = kernel_size
        self.channel_in = channel_in
        self.channel_out = channel_out
        self.padding = padding
        self.stride = stride
        # 打印层配置信息
        print('\tConvolutional layer with kernel size %d, input channel %d, output channel %d.' % (self.kernel_size, self.channel_in, self.channel_out))
    
    def init_param(self, std=0.01):
        """参数初始化
        权重使用正态分布初始化（均值0，标准差std）
        偏置初始化为0
        
        Args:
            std: 权重初始化的标准差，默认0.01
        """
        # 初始化权重张量 [输入通道, 卷积核高, 卷积核宽, 输出通道]
        self.weight = np.random.normal(loc=0.0, scale=std, size=(self.channel_in, self.kernel_size, self.kernel_size, self.channel_out))
        # 初始化偏置向量 [输出通道]
        self.bias = np.zeros([self.channel_out])

    def forward(self, input):  # 前向传播的计算
        start_time = time.time()
        self.input = input # [N, C, H, W] 保存输入用于反向传播
        # 边界填充处理
        height = self.input.shape[2]+2*self.padding
        width = self.input.shape[3]+2*self.padding
        self.input_pad = np.zeros([self.input.shape[0], self.input.shape[1], height, width])
        # 执行零填充操作
        self.input_pad[:, :, self.padding:self.padding+self.input.shape[2], self.padding:self.padding+self.input.shape[3]] = self.input
        # 计算输出特征图尺寸
        height_out = (height-self.kernel_size+self.stride)//self.stride
        width_out = (height-self.kernel_size+self.stride)//self.stride 
        # 初始化输出特征图
        self.output = np.zeros([self.input.shape[0], self.channel_out, height_out, width_out])
        # 四重循环实现卷积操作
        for idxn in range(self.input.shape[0]):        # 遍历批次
            for idxc in range(self.channel_out):       # 遍历输出通道
                for idxh in range(height_out):         # 遍历输出高度
                    for idxw in range(width_out):      # 遍历输出宽度
                        # 计算卷积核与输入区域的点积，加上偏置
                        self.output[idxn, idxc, idxh, idxw] = np.sum(
                            self.weight[:, :, :, idxc] * 
                            self.input_pad[idxn, :, 
                                idxh*self.stride:idxh*self.stride+self.kernel_size,
                                idxw*self.stride:idxw*self.stride+self.kernel_size]
                        ) + self.bias[idxc]
        return self.output

    def load_param(self, weight, bias):  # 参数加载
        # 验证参数形状匹配
        assert self.weight.shape == weight.shape
        assert self.bias.shape == bias.shape
        # 加载预训练参数
        self.weight = weight
        self.bias = bias

class MaxPoolingLayer(object):
    def __init__(self, kernel_size, stride): # 最大池化层的初始化
        # 初始化池化层参数
        self.kernel_size = kernel_size
        self.stride = stride
        # 打印层配置信息
        print('\tMax pooling layer with kernel size %d, stride %d.' % (self.kernel_size, self.stride))
    
    def forward(self, input):
        start_time = time.time()
        self.input = input # [N, C, H, W] 保存输入用于反向传播
        # 计算输出特征图尺寸
        height_out = (self.input.shape[2]-self.kernel_size+self.stride)//self.stride
        width_out = (self.input.shape[3]-self.kernel_size+self.stride)//self.stride
        # 初始化输出特征图
        self.output = np.zeros([self.input.shape[0], self.input.shape[1], height_out, width_out])
        # 四重循环实现最大池化
        for idxn in range(self.input.shape[0]):        # 遍历批次
            for idxc in range(self.input.shape[1]):    # 遍历通道
                for idxh in range(height_out):         # 遍历输出高度
                    for idxw in range(width_out):      # 遍历输出宽度
                        # 取池化窗口内的最大值
                        self.output[idxn, idxc, idxh, idxw] = self.input[
                            idxn, idxc, 
                            idxh*self.stride:idxh*self.stride+self.kernel_size,
                            idxw*self.stride:idxw*self.stride+self.kernel_size
                        ].max()
        return self.output

class FlattenLayer(object):
    def __init__(self, input_shape, output_shape):  # 扁平化层的初始化
        # 初始化输入输出形状
        self.input_shape = input_shape
        self.output_shape = output_shape
        # 验证形状元素总数一致
        assert np.prod(self.input_shape) == np.prod(self.output_shape)
        # 打印层配置信息
        print('\tFlatten layer with input shape %s, output shape %s.' % (str(self.input_shape), str(self.output_shape)))
    
    def forward(self, input):   # 前向传播的计算
        # 验证输入形状匹配
        assert list(input.shape[1:]) == list(self.input_shape)
        # 调整维度顺序 [N, C, H, W] -> [N, H, W, C]
        self.input = np.transpose(input, [0, 2, 3, 1])
        # 重塑形状为指定输出维度
        self.output = self.input.reshape([self.input.shape[0]] + list(self.output_shape))
        # 显示输出矩阵信息（当前被注释）
        show_matrix(self.output, 'flatten out ')
        return self.output
