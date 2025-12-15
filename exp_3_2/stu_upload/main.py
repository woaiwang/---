import sys
# 使用 insert(0, ...) 将 pycnnl 模块所在的具体目录加到搜索路径的最前面
# 这样 Python 会直接进入该目录查找 .so 或 .py 文件，而不是导入文件夹本身
sys.path.insert(0, '/opt/code_chap_2_3/pycnnl')

# 注意：不要将父目录 '/opt/code_chap_2_3' 加入 path，或者确保它在 pycnnl 之后
# sys.path.append('/opt/code_chap_2_3') 

from stu_upload.vgg19_demo import VGG19
import time
import numpy as np
import os
import scipy.io

def evaluate(vgg):
    start = time.time()
    vgg.forward()
    end = time.time()
    print('inference time: %f'%(end - start))
    result = vgg.net.getOutputData()
    prob = max(result)
    top1 = result.index(prob)
    print('Classification result: id = %d, prob = %f'%(top1, prob))


if __name__ == '__main__':
    vgg = VGG19()
   
    vgg.build_model(param_path='../imagenet-vgg-verydeep-19.mat')
    vgg.load_model()
    vgg.load_image('../cat1.jpg')
    #evaluate(vgg)
    for i in range(10):
        evaluate(vgg)

