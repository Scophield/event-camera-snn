import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms

# 二值激活 STE (和Stage1保持一致)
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


class Stage2_BinarizedNet(nn.Module):
    def __init__(self, T=6):
        super().__init__()
        self.T = T
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.bn_fc1 = nn.BatchNorm1d(128)

        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        B = x.shape[0]
        time_outputs = []
        # Stage2：重复送入同一张图片，各时间步独立计算，无中间层时序交互
        for t in range(self.T):
            x_t = x

            xi = self.conv1(x_t)
            xi = self.bn1(xi)
            xi = binary_act(xi)
            xi = F.max_pool2d(xi, 2)

            xi = self.conv2(xi)
            xi = self.bn2(xi)
            xi = binary_act(xi)
            xi = F.max_pool2d(xi, 2)

            xi = torch.flatten(xi, 1)
            xi = self.fc1(xi)
            xi = self.bn_fc1(xi)
            xi = binary_act(xi)

            xi = self.fc2(xi)
            time_outputs.append(xi)

        all_out = torch.stack(time_outputs, dim=0)
        final = torch.mean(all_out, dim=0)
        return F.log_softmax(final, dim=1)


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, transform=transform)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)


def train_stage2():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Stage2_BinarizedNet(T=6).to(device)

    # 调小学习率，增加weight decay，余弦退火抑制震荡
    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=2e-4)
    epochs = 8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            out = model(data)
            loss = F.nll_loss(out, target)
            loss.backward()
            optimizer.step()

            if batch_idx % 200 == 0:
                print(f"epoch {epoch} batch loss {loss.item():.4f}")

        # --------评估完整训练集 60000----------
        model.eval()
        train_loss = 0
        train_correct = 0
        with torch.no_grad():
            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                out = model(data)
                train_loss += F.nll_loss(out, target, reduction='sum').item()
                pred = out.argmax(dim=1, keepdim=True)
                train_correct += pred.eq(target.view_as(pred)).sum().item()
        train_loss /= len(train_loader.dataset)
        train_acc = 100.0 * train_correct / len(train_loader.dataset)
        print(f"\n>>> Train set: Avg loss:{train_loss:.4f}, Acc: {train_correct}/60000 ({train_acc:.2f}%)")

        # --------评估测试集 10000----------
        test_loss = 0
        test_correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                out = model(data)
                test_loss += F.nll_loss(out, target, reduction='sum').item()
                pred = out.argmax(dim=1, keepdim=True)
                test_correct += pred.eq(target.view_as(pred)).sum().item()
        test_loss /= len(test_loader.dataset)
        test_acc = 100.0 * test_correct / len(test_loader.dataset)
        print(f">>> Test  set: Avg loss:{test_loss:.4f}, Acc: {test_correct}/10000 ({test_acc:.2f}%)")

        # 保存最优权重
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), "stage2_best.pt")
            print(f"★ 保存最优模型，best test acc = {best_acc:.2f}%\n")
        else:
            print("")

        scheduler.step()

    print(f"\n训练结束，全局最佳测试准确率：{best_acc:.2f}%")
    return model


if __name__ == "__main__":
    train_stage2()
