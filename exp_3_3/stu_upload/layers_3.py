# coding:utf-8
import numpy as np
import struct
import os
import scipy.io
import time

class ContentLossLayer(object):
    def __init__(self):
        print('\tContent loss layer.')
    def forward(self, input_layer, content_layer):
         # TODO： 计算风格迁移图像和目标内容图像的内容损失
        # 确保输入层和目标内容层形状相同
        assert input_layer.shape == content_layer.shape
        # 计算内容损失：使用均方误差损失函数
        # 将输入层和目标内容层展平后计算差异的平方和，然后归一化
        loss = 0.5 * np.sum((input_layer.reshape(-1) - content_layer.reshape(-1))**2) / input_layer.size
        return loss
    def backward(self, input_layer, content_layer):
        # TODO： 计算内容损失的反向传播
        # 确保输入层和目标内容层形状相同
        assert input_layer.shape == content_layer.shape
        # 计算梯度：输入层与目标内容层的差异除以元素总数
        bottom_diff = (input_layer - content_layer) / input_layer.size
        return bottom_diff

class StyleLossLayer(object):
    def __init__(self):
        print('\tStyle loss layer.')
    
    def forward(self, input_layer, style_layer):
        # TODO： 计算风格迁移图像和目标风格图像的Gram 矩阵
        # 将风格层重塑为 [batch_size, channels, height*width] 的形状
        style_layer_reshape = np.reshape(style_layer, [style_layer.shape[0], style_layer.shape[1], -1])
        # 计算目标风格图像的Gram矩阵：每个样本的 style_layer_reshape 与其转置的矩阵乘积
        self.gram_style = np.array([np.matmul(style_layer_reshape[i,:,:], style_layer_reshape[i,:,:].T) for i in range(style_layer.shape[0])])
        
        # 将输入层重塑为 [batch_size, channels, height*width] 的形状
        self.input_layer_reshape = np.reshape(input_layer, [input_layer.shape[0], input_layer.shape[1], -1])
        # 初始化输入层的Gram矩阵，形状为 [batch_size, channels, channels]
        self.gram_input = np.zeros([input_layer.shape[0], input_layer.shape[1], input_layer.shape[1]])
        # 计算每个样本的输入层Gram矩阵
        for idxn in range(input_layer.shape[0]):
            self.gram_input[idxn, :, :] = np.matmul(self.input_layer_reshape[idxn,:,:], self.input_layer_reshape[idxn,:,:].T)
        
        # 计算归一化因子：M = 特征图面积 (height*width)，N = 通道数
        M = input_layer.shape[2] * input_layer.shape[3]
        N = input_layer.shape[1]
        self.div = M * M * N * N  # 归一化除数
        
        # TODO： 计算风格迁移图像和目标风格图像的风格损失
        # 计算Gram矩阵的差异
        style_diff = self.gram_input - self.gram_style 
        # 计算风格损失：差异的平方和，除以归一化因子、批次大小和4（可能用于平均）
        loss = np.sum(style_diff**2) / self.div / style_layer.shape[0] / 4
        return loss
    
    def backward(self, input_layer, style_layer):
        # 初始化梯度矩阵，形状为 [batch_size, channels, height*width]
        bottom_diff = np.zeros([input_layer.shape[0], input_layer.shape[1], input_layer.shape[2]*input_layer.shape[3]])
        
        # 对每个样本计算梯度
        for idxn in range(input_layer.shape[0]):
            # TODO： 计算风格损失的反向传播
            # 计算梯度：(Gram矩阵差异的转置) 与 (输入层重塑矩阵) 的矩阵乘积
            # 然后除以归一化因子和批次大小
            bottom_diff[idxn, :, :] = np.matmul((self.gram_input[idxn,:,:] - self.gram_style[idxn,:,:]).T, self.input_layer_reshape[idxn,:,:]) / self.div / style_layer.shape[0]
        
        # 将梯度重塑回原始输入层的形状
        bottom_diff = np.reshape(bottom_diff, input_layer.shape)
        return bottom_diff