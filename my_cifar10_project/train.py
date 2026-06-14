"""
CIFAR-10 图像分类训练脚本
比较 VGG 和 VGG+BatchNorm 的效果
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm

# 添加路径
import sys
sys.path.append('codes_for_pj')

# 导入模块
from data.loaders import get_cifar_loader
from models.vgg import VGG_A, VGG_A_BatchNorm


def set_seed(seed=42):
    """固定随机种子，让结果可以复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_accuracy(model, dataloader, device):
    """计算准确率"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total


def train_one_epoch(model, train_loader, optimizer, criterion, device):
    """训练一个epoch"""
    model.train()
    losses = []
    
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
    
    return sum(losses) / len(losses), losses


def train_model(model, model_name, train_loader, val_loader, lr=0.001, epochs=15, device='cpu'):
    """训练模型并记录数据"""
    
    print(f"\n开始训练: {model_name}")
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {total_params:,}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    epoch_losses = []
    all_step_losses = []
    train_accs = []
    val_accs = []
    
    for epoch in range(epochs):
        avg_loss, step_losses = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        
        epoch_losses.append(avg_loss)
        all_step_losses.extend(step_losses)
        
        train_acc = get_accuracy(model, train_loader, device)
        val_acc = get_accuracy(model, val_loader, device)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
    
    return {
        'name': model_name,
        'epoch_losses': epoch_losses,
        'step_losses': all_step_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'final_val_acc': val_accs[-1],
        'params': total_params
    }


def plot_comparison(results_list, save_path):
    """画对比图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图：Loss
    for r in results_list:
        axes[0].plot(r['epoch_losses'], label=r['name'])
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # 右图：准确率
    for r in results_list:
        axes[1].plot(r['val_accs'], label=r['name'])
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"图片已保存: {save_path}")


def plot_loss_landscape(results_dict, model_name, save_path):
    """画Loss Landscape图"""
    plt.figure(figsize=(12, 6))
    
    # 找出最大步数
    max_steps = max([len(r['step_losses']) for r in results_dict.values()])
    
    min_curve = []
    max_curve = []
    
    for step_idx in range(max_steps):
        losses_at_step = []
        for lr, results in results_dict.items():
            step_losses = results['step_losses']
            if step_idx < len(step_losses):
                losses_at_step.append(step_losses[step_idx])
        
        if losses_at_step:
            min_curve.append(min(losses_at_step))
            max_curve.append(max(losses_at_step))
        else:
            min_curve.append(float('nan'))
            max_curve.append(float('nan'))
    
    steps = range(len(min_curve))
    plt.plot(steps, min_curve, 'b-', label='Min Loss', linewidth=1)
    plt.plot(steps, max_curve, 'r-', label='Max Loss', linewidth=1)
    plt.fill_between(steps, min_curve, max_curve, alpha=0.3, color='gray')
    
    plt.xlabel('Training Step')
    plt.ylabel('Loss')
    plt.title(f'Loss Landscape - {model_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"图片已保存: {save_path}")


def main():
    # 设置
    set_seed(2020)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建保存目录
    os.makedirs('reports/figures', exist_ok=True)
    os.makedirs('models_saved', exist_ok=True)
    
    # 加载数据
    print("加载数据中...")
    train_loader = get_cifar_loader(train=True, batch_size=128, num_workers=2)
    val_loader = get_cifar_loader(train=False, batch_size=128, num_workers=2)
    print(f"训练集: {len(train_loader.dataset)} 张图片")
    print(f"验证集: {len(val_loader.dataset)} 张图片")
    
    # ========== 任务1：比较有无BN ==========
    print("\n" + "="*50)
    print("任务1：比较 VGG 和 VGG+BN")
    print("="*50)
    
    # 训练普通VGG
    model_vgg = VGG_A()
    results_vgg = train_model(
        model_vgg, "VGG (无BN)", 
        train_loader, val_loader, 
        lr=0.001, epochs=15, device=device
    )
    
    # 训练带BN的VGG
    model_bn = VGG_A_BatchNorm()
    results_bn = train_model(
        model_bn, "VGG + BN", 
        train_loader, val_loader, 
        lr=0.001, epochs=15, device=device
    )
    
    # 画对比图
    plot_comparison(
        [results_vgg, results_bn],
        'reports/figures/bn_comparison.png'
    )
    
    # 打印结果
    print("\n" + "="*50)
    print("最终结果对比:")
    print(f"VGG (无BN): 准确率 = {results_vgg['final_val_acc']:.2f}%, 参数量 = {results_vgg['params']:,}")
    print(f"VGG + BN:   准确率 = {results_bn['final_val_acc']:.2f}%, 参数量 = {results_bn['params']:,}")
    
    # ========== 任务2：Loss Landscape分析 ==========
    print("\n" + "="*50)
    print("任务2：Loss Landscape 分析")
    print("="*50)
    
    learning_rates = [0.0001, 0.0005, 0.001, 0.005]
    
    # 对普通VGG做分析
    print("\n>>> 对 VGG (无BN) 进行 Loss Landscape 分析...")
    results_vgg_lr = {}
    for lr in learning_rates:
        print(f"\n学习率: {lr}")
        model = VGG_A()
        results = train_model(
            model, f"VGG_lr={lr}",
            train_loader, val_loader,
            lr=lr, epochs=8, device=device
        )
        results_vgg_lr[lr] = results
    
    plot_loss_landscape(
        results_vgg_lr, "VGG (无BN)",
        'reports/figures/loss_landscape.png'
    )
    
    # 对带BN的VGG做分析
    print("\n>>> 对 VGG+BN 进行 Loss Landscape 分析...")
    results_bn_lr = {}
    for lr in learning_rates:
        print(f"\n学习率: {lr}")
        model = VGG_A_BatchNorm()
        results = train_model(
            model, f"BN_lr={lr}",
            train_loader, val_loader,
            lr=lr, epochs=8, device=device
        )
        results_bn_lr[lr] = results
    
    plot_loss_landscape(
        results_bn_lr, "VGG+BN",
        'reports/figures/loss_landscape_with_bn.png'
    )
    
    print("\n" + "="*50)
    print("全部完成！")
    print("图片保存在: reports/figures/")
    print("="*50)


if __name__ == '__main__':
    main()