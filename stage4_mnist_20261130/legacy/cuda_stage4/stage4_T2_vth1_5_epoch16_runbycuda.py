import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 二值激活 STE，与Stage1/2保持一致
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

# LIF脉冲STE，解决比较操作不可导
class SpikeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mem, v_th):
        ctx.save_for_backward(mem, torch.tensor(v_th))
        spike = (mem >= v_th).float()
        return spike
    @staticmethod
    def backward(ctx, grad_output):
        mem, v_th = ctx.saved_tensors
        grad = grad_output.clone()
        grad = grad * ((mem >= v_th - 1.0) & (mem <= v_th + 1.0)).float()
        return grad, None

def spike_ste(mem, v_th):
    return SpikeSTE.apply(mem, v_th)


class Stage4_BinarizedSNN(nn.Module):
    def __init__(self, T=2, v_th=1.5):
        super().__init__()
        self.T = T
        self.v_th = v_th
        # 和模板完全一样的网络结构，关闭bias
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)

        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.bn_fc1 = nn.BatchNorm1d(128)

        self.fc2 = nn.Linear(128, 10)

        # 膜电位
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
            xi = binary_act(xi)

            if self.mem_conv1 is None:
                self.mem_conv1 = torch.zeros_like(xi)
            self.mem_conv1 = self.mem_conv1 + xi
            # LIF 脉冲发放+硬重置
            spike1 = spike_ste(self.mem_conv1, self.v_th)
            self.mem_conv1 = self.mem_conv1 * (1 - spike1)
            xi = spike1

            xi = F.max_pool2d(xi, 2)

            # Conv2
            xi = self.conv2(xi)
            xi = self.bn2(xi)
            xi = binary_act(xi)

            if self.mem_conv2 is None:
                self.mem_conv2 = torch.zeros_like(xi)
            self.mem_conv2 = self.mem_conv2 + xi
            spike2 = spike_ste(self.mem_conv2, self.v_th)
            self.mem_conv2 = self.mem_conv2 * (1 - spike2)
            xi = spike2

            xi = F.max_pool2d(xi, 2)

            # FC1
            xi = torch.flatten(xi, 1)
            xi = self.fc1(xi)
            xi = self.bn_fc1(xi)
            xi = binary_act(xi)

            if self.mem_fc1 is None:
                self.mem_fc1 = torch.zeros_like(xi)
            self.mem_fc1 = self.mem_fc1 + xi
            spike_fc = spike_ste(self.mem_fc1, self.v_th)
            self.mem_fc1 = self.mem_fc1 * (1 - spike_fc)
            xi = spike_fc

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


def train_stage4(T=2, v_th=1.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    suffix = "cuda" if torch.cuda.is_available() else "cpu"
    model = Stage4_BinarizedSNN(T=T, v_th=v_th).to(device)

    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=2e-4)
    epochs = 16
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    epoch_list = []
    train_loss_list = []
    train_acc_list = []
    test_loss_list = []
    test_acc_list = []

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

        # 评估训练集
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

        # 评估测试集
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

        epoch_list.append(epoch)
        train_loss_list.append(train_loss)
        train_acc_list.append(train_acc)
        test_loss_list.append(test_loss)
        test_acc_list.append(test_acc)

        print(f"\n>>> Train set: Avg loss:{train_loss:.4f}, Acc: {train_correct}/60000 ({train_acc:.2f}%)")
        print(f">>> Test  set: Avg loss:{test_loss:.4f}, Acc: {test_correct}/10000 ({test_acc:.2f}%)")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), f"stage4_T2_vth1.5_epoch16_best_{suffix}.pt")
            print(f"★ 保存最优模型，best test acc = {best_acc:.2f}%\n")
        else:
            print("")

        scheduler.step()

    print(f"\n训练结束，全局最佳测试准确率：{best_acc:.2f}%")

    # 绘图 和模板格式对齐
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    # Loss
    ax1.plot(epoch_list, train_loss_list, 'o-', label='Train Loss')
    ax1.plot(epoch_list, test_loss_list, 's-', label='Test Loss')
    for e, v in zip(epoch_list, train_loss_list):
        ax1.annotate(f'{v:.4f}', (e, v), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=7, color='tab:blue')
    for e, v in zip(epoch_list, test_loss_list):
        ax1.annotate(f'{v:.4f}', (e, v), textcoords="offset points", xytext=(0, -14), ha='center', fontsize=7, color='tab:orange')
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Stage4 T=2, v_th=1.5, epoch=16 Loss Curve")
    ax1.legend()
    ax1.grid(True)

    # Acc
    ax2.plot(epoch_list, train_acc_list, 'o-', label='Train Acc')
    ax2.plot(epoch_list, test_acc_list, 's-', label='Test Acc')
    for e, v in zip(epoch_list, train_acc_list):
        ax2.annotate(f'{v:.2f}', (e, v), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=7, color='tab:blue')
    for e, v in zip(epoch_list, test_acc_list):
        ax2.annotate(f'{v:.2f}', (e, v), textcoords="offset points", xytext=(0, -14), ha='center', fontsize=7, color='tab:orange')
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Stage4 T=2, v_th=1.5, epoch=16 Accuracy Curve")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(f"stage4_T2_vth1.5_epoch16_plot_{suffix}.png", dpi=300)
    plt.show()

    return model


if __name__ == "__main__":
    train_stage4(T=2, v_th=1.5)