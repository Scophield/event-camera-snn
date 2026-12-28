import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import os

# ================= 1. 纯推理网络结构 =================
# 为了兼容性和推理速度，去掉了求导 STE，直接写前向逻辑
class Stage4_BinarizedSNN_Inference(nn.Module):
    def __init__(self, T=2, v_th=0.1):
        super().__init__()
        self.T = T
        self.v_th = v_th
        
        # 结构必须与训练时完全一致
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)

        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.bn_fc1 = nn.BatchNorm1d(128)

        self.fc2 = nn.Linear(128, 10)

        self.mem_conv1 = None
        self.mem_conv2 = None
        self.mem_fc1 = None

    def reset_mem(self):
        self.mem_conv1 = None
        self.mem_conv2 = None
        self.mem_fc1 = None

    def forward(self, x):
        B = x.shape[0]
        self.reset_mem()
        time_outputs = []

        for t in range(self.T):
            x_t = x

            # Conv1
            xi = self.conv1(x_t)
            xi = self.bn1(xi)
            xi = torch.sign(xi)  # 原 binary_act

            if self.mem_conv1 is None:
                self.mem_conv1 = torch.zeros_like(xi)
            self.mem_conv1 = self.mem_conv1 + xi
            spike1 = (self.mem_conv1 >= self.v_th).float()  # 原 spike_ste
            self.mem_conv1 = self.mem_conv1 * (1 - spike1)
            xi = spike1

            xi = F.max_pool2d(xi, 2)

            # Conv2
            xi = self.conv2(xi)
            xi = self.bn2(xi)
            xi = torch.sign(xi)

            if self.mem_conv2 is None:
                self.mem_conv2 = torch.zeros_like(xi)
            self.mem_conv2 = self.mem_conv2 + xi
            spike2 = (self.mem_conv2 >= self.v_th).float()
            self.mem_conv2 = self.mem_conv2 * (1 - spike2)
            xi = spike2

            xi = F.max_pool2d(xi, 2)

            # FC1
            xi = torch.flatten(xi, 1)
            xi = self.fc1(xi)
            xi = self.bn_fc1(xi)
            xi = torch.sign(xi)

            if self.mem_fc1 is None:
                self.mem_fc1 = torch.zeros_like(xi)
            self.mem_fc1 = self.mem_fc1 + xi
            spike_fc = (self.mem_fc1 >= self.v_th).float()
            self.mem_fc1 = self.mem_fc1 * (1 - spike_fc)
            xi = spike_fc

            xi = self.fc2(xi)
            time_outputs.append(xi)

        all_out = torch.stack(time_outputs, dim=0)
        final = torch.mean(all_out, dim=0)
        return F.log_softmax(final, dim=1)


# ================= 2. 推理主程序 =================

def test_saved_model(weight_path, T, v_th):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if not os.path.exists(weight_path):
        print(f"错误: 找不到权重文件 {weight_path}")
        return

    print(f"加载模型: {weight_path} (T={T}, v_th={v_th})")
    model = Stage4_BinarizedSNN_Inference(T=T, v_th=v_th).to(device)
    
    # 兼容不同版本的 PyTorch 加载方式
    try:
        state_dict = torch.load(weight_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(weight_path, map_location=device)
        
    model.load_state_dict(state_dict)
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

    test_correct = 0
    test_loss = 0
    print("开始测试...")
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            out = model(data)
            
            test_loss += F.nll_loss(out, target, reduction='sum').item()
            pred = out.argmax(dim=1, keepdim=True)
            test_correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    test_acc = 100.0 * test_correct / len(test_loader.dataset)

    print(f"\n测试集结果:")
    print(f"Avg loss: {test_loss:.4f}")
    print(f"Accuracy: {test_correct}/{len(test_loader.dataset)} ({test_acc:.2f}%)\n")


if __name__ == "__main__":
    # 在这里修改你的文件路径和对应的参数
    TARGET_WEIGHT_PATH = "stage4_T6_vth0.5_epoch8_best_cuda.pt" 
    T_PARAM = 6
    V_TH_PARAM = 0.5

    test_saved_model(TARGET_WEIGHT_PATH, T_PARAM, V_TH_PARAM)