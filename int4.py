import torch
import sys

# 将 src 目录添加到模块路径中，以便正确导入 model
sys.path.append('/hy-tmp/EDSR/src')  # 修改为你项目中的 src 目录路径

# 导入模型
from model import edsr_quant  # 确保 model 目录下有 edsr_quant.py

# 创建 EDSR 模型实例
model = edsr_quant.EDSR_Quant()  # 根据你的实际模型名称，确认是否是 EDSR_Quant

# 加载保存的权重
checkpoint = torch.load('/hy-tmp/EDSR/experiment/edsr_Finsh/model/model_best.pt')

# 将权重加载到模型中
model.load_state_dict(checkpoint)

# 遍历模型的所有模块，检查权重
for name, param in model.named_parameters():
    if 'weight' in name:  # 只检查权重
        print(f"Layer: {name}")
        print(f"Data type of weights: {param.dtype}")  # 打印数据类型
        print(f"Tensor data (first 10 elements): {param.data.flatten()[:10]}")  # 显示前10个元素
        print(f"Min value: {param.data.min()}, Max value: {param.data.max()}")  # 最小值和最大值
