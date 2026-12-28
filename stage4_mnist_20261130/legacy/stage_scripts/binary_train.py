import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms

# ========== 新增：二值激活+STE ==========
class BinaryActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.sign(x)

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        grad = grad_output.clone()
        grad = grad * ((x >= -1.0) & (x <= 1.0)).float()
        return grad

def binary_act(x):
    return BinaryActivation.apply(x)
# ========================================
 
# 1. 定义CNN模型架构
class MNIST_CNN(nn.Module):
    def __init__(self):
        super(MNIST_CNN, self).__init__()
        # 第一层卷积: 输入通道1(灰度图), 输出通道16, 卷积核3x3
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        # 第二层卷积: 输入通道16, 输出通道32, 卷积核3x3
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        # 全连接层1: 特征图经过两次 2x2 最大池化后，尺寸从 28x28 降至 7x7
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        # 全连接层2: 输出10个类别
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # x 形状: [batch_size, 1, 28, 28]
        x = self.conv1(x)
        x = binary_act(x)
        x = F.max_pool2d(x, 2) # 降采样到 14x14
        
        x = self.conv2(x)
        x = binary_act(x)
        x = F.max_pool2d(x, 2) # 降采样到 7x7
        
        # 展平特征图以送入全连接层
        x = torch.flatten(x, 1) 
        x = self.fc1(x)
        x = binary_act(x)
        
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

# 2. 数据加载与预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)) # MNIST的全局均值和标准差
])

train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, transform=transform)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

# 3. 训练与测试逻辑
def train_and_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MNIST_CNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 3
    for epoch in range(1, epochs + 1):
        # 训练阶段
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()
            
            if batch_idx % 200 == 0:
                print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}] \tLoss: {loss.item():.6f}')

        # 测试阶段
        model.eval()
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                test_loss += F.nll_loss(output, target, reduction='sum').item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        test_loss /= len(test_loader.dataset)
        print(f'\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({100. * correct / len(test_loader.dataset):.0f}%)\n')
        
    return model

if __name__ == '__main__':
    trained_model = train_and_test()