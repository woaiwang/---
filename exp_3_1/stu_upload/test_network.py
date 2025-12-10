
import numpy as np
from layers_1 import FullyConnectedLayer, ReLULayer, SoftmaxLossLayer
from layers_2 import ConvolutionalLayer, MaxPoolingLayer, FlattenLayer

# 随机生成一张“图片”数据，形状为 [batch, channel, height, width]
x = np.random.randn(2, 3, 16, 16).astype(np.float32)  # 批次2，通道3，16x16
label = np.array([0, 1])  # 两个样本的标签

# 构建一个简单的网络
conv = ConvolutionalLayer(kernel_size=3, channel_in=3, channel_out=4, padding=1, stride=1)  # 3x3卷积核
conv.init_param()
pool = MaxPoolingLayer(kernel_size=2, stride=2)

# 经过conv和pool后，输出形状为[2, 4, 8, 8]
flatten = FlattenLayer([4, 8, 8], [256])
fc = FullyConnectedLayer(num_input=256, num_output=2)
fc.init_param()
relu = ReLULayer()
softmax = SoftmaxLossLayer()

# 前向传播
out = conv.forward(x)
out = pool.forward(out)
out = flatten.forward(out)
out = fc.forward(out)
out = relu.forward(out)
prob = softmax.forward(out)
loss = softmax.get_loss(label)
print("前向传播输出概率：", prob)
print("损失：", loss)

# 反向传播（只做一轮）
diff = softmax.backward()
diff = relu.backward(diff)
diff = fc.backward(diff)
# 这里只演示全连接层参数更新
fc.update_param(lr=0.01)
print("参数更新后，fc层权重均值：", fc.weight.mean())