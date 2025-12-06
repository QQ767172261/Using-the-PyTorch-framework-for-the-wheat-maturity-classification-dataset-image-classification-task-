小麦成熟度分类数据集
小麦成长过程中七个阶段成熟度分类数据集；
数据集共有12834张，已划分训练集10695张、测试集2139张；![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/83c6088171124f8cabec75e0b406b57a.png)
【小麦成熟度分类数据集】
小麦成长过程中七个阶段成熟度分类数据集；
数据集共有12834张，已划分训练集10695张、测试集2139张；
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cf9ed523272149f497cdfbd3b991461b.png)

类别及个数 （train/test)：
Crown Root 冠根期 3057/611
Tillering 抽穗期 1389/278
Mid Vegetative Phase 中生长期 689/138
Booting 出穗期 1721/343
Heading 开花期 1092/218
Anthesis 花粉散落期 421/84
Milking 结实期 2335/467![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/42f580be04974af9ba8cf8912ccb8c60.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1537219c19db48029ff12bed58472228.png)
好的，你提供的小麦成熟度分类数据集包含12834张图片，并且已经划分了训练集和测试集。类别为七个阶段：冠根期、抽穗期、中生长期、出穗期、开花期、花粉散落期和结实期。每个类别的样本数量也已给出。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/040ffc73878042d2b7ae4f76981c307c.png)


我们将使用这些数据来训练一个图像分类模型。具体来说，我们将使用PyTorch框架来进行图像分类任务。

以下是详细的步骤和代码示例，帮助你开始使用这个数据集进行训练和评估。

### 项目结构

```
wheat_maturity_classification/
├── main.py
├── train.py
├── evaluate.py
├── infer.py
├── visualize.py
├── datasets/
│   ├── wheat_images/
│   │   ├── train/
│   │   │   ├── Crown_Root/
│   │   │   ├── Tillering/
│   │   │   ├── Mid_Vegetative_Phase/
│   │   │   ├── Booting/
│   │   │   ├── Heading/
│   │   │   ├── Anthesis/
│   │   │   └── Milking/
│   │   └── test/
│   │       ├── Crown_Root/
│   │       ├── Tillering/
│   │       ├── Mid_Vegetative_Phase/
│   │       ├── Booting/
│   │       ├── Heading/
│   │       ├── Anthesis/
│   │       └── Milking/
├── best_wheat_model.pth
├── requirements.txt
└── config.yaml
```

### 文件内容

#### requirements.txt
```plaintext
torch==1.9.0+cu111
torchvision==0.10.0+cu111
matplotlib
numpy
pandas
albumentations
pyyaml
```

#### config.yaml
配置文件用于存储训练参数：
```yaml
train:
  dataset_dir: ./datasets/wheat_images/train
  batch_size: 32
  epochs: 50
  learning_rate: 0.001
  img_size: 224
  num_classes: 7

test:
  dataset_dir: ./datasets/wheat_images/test
  batch_size: 32
  img_size: 224
```

### 数据准备

1. **确认数据集目录结构**:
    确保你的数据集已经按照上述结构组织好：
    ```
    datasets/
    └── wheat_images/
        ├── train/
        │   ├── Crown_Root/
        │   ├── Tillering/
        │   ├── Mid_Vegetative_Phase/
        │   ├── Booting/
        │   ├── Heading/
        │   ├── Anthesis/
        │   └── Milking/
        └── test/
            ├── Crown_Root/
            ├── Tillering/
            ├── Mid_Vegetative_Phase/
            ├── Booting/
            ├── Heading/
            ├── Anthesis/
            └── Milking/
    ```

2. **检查 `config.yaml` 文件**:
    确认 `config.yaml` 文件中的路径和参数正确无误。

### 训练脚本

#### train.py
```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import yaml

# 加载配置文件
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# 定义数据预处理
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((config['train']['img_size'], config['train']['img_size'])),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'test': transforms.Compose([
        transforms.Resize((config['test']['img_size'], config['test']['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
}

# 加载数据集
image_datasets = {x: datasets.ImageFolder(root=config[x]['dataset_dir'], transform=data_transforms[x]) for x in ['train', 'test']}
dataloaders = {x: DataLoader(image_datasets[x], batch_size=config[x]['batch_size'], shuffle=True, num_workers=4) for x in ['train', 'test']}
dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'test']}
class_names = image_datasets['train'].classes

# 选择设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 加载预训练的ResNet模型
model = models.resnet18(pretrained=True)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, config['train']['num_classes'])
model = model.to(device)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=config['train']['learning_rate'], momentum=0.9)

# 训练函数
def train_model(model, criterion, optimizer, num_epochs):
    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        # 每个周期有两个阶段：训练和验证
        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()  # 设置模型为训练模式
            else:
                model.eval()   # 设置模型为评估模式

            running_loss = 0.0
            running_corrects = 0

            # 迭代数据
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # 清零梯度
                optimizer.zero_grad()

                # 前向传播
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # 反向传播和优化仅在训练阶段
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # 统计
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

        print()

    return model

# 训练模型
model = train_model(model, criterion, optimizer, num_epochs=config['train']['epochs'])

# 保存最佳模型
torch.save(model.state_dict(), 'best_wheat_model.pth')
```

### 评估脚本

#### evaluate.py
```python
import torch
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import yaml
import numpy as np
import matplotlib.pyplot as plt

# 加载配置文件
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# 定义数据预处理
data_transforms = {
    'test': transforms.Compose([
        transforms.Resize((config['test']['img_size'], config['test']['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
}

# 加载数据集
image_datasets = {x: datasets.ImageFolder(root=config[x]['dataset_dir'], transform=data_transforms[x]) for x in ['test']}
dataloaders = {x: DataLoader(image_datasets[x], batch_size=config[x]['batch_size'], shuffle=False, num_workers=4)}
dataset_sizes = {x: len(image_datasets[x]) for x in ['test']}
class_names = image_datasets['test'].classes

# 选择设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 加载预训练的ResNet模型并加载权重
model = models.resnet18(pretrained=False)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, config['train']['num_classes'])
model.load_state_dict(torch.load('best_wheat_model.pth'))
model = model.to(device)

# 评估模型
def evaluate_model(model):
    model.eval()   # 设置模型为评估模式
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in dataloaders['test']:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    print(f'Test Accuracy: {accuracy:.4f}')

evaluate_model(model)
```

### 推理脚本

#### infer.py
```python
import torch
from torchvision import models, transforms
from PIL import Image
import yaml
import matplotlib.pyplot as plt

# 加载配置文件
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# 定义数据预处理
data_transforms = transforms.Compose([
    transforms.Resize((config['test']['img_size'], config['test']['img_size'])),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 选择设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 加载预训练的ResNet模型并加载权重
model = models.resnet18(pretrained=False)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, config['train']['num_classes'])
model.load_state_dict(torch.load('best_wheat_model.pth'))
model = model.to(device)
model.eval()   # 设置模型为评估模式

def predict_image(image_path):
    image = Image.open(image_path).convert('RGB')
    input_tensor = data_transforms(image)
    input_batch = input_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_batch)
        _, predicted_idx = torch.max(output, 1)
        predicted_class = class_names[predicted_idx.item()]

    plt.imshow(image)
    plt.title(f'Predicted Class: {predicted_class}')
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    image_path = 'path/to/your/image.jpg'  # 替换为你的图像路径
    predict_image(image_path)
```

### 可视化脚本

#### visualize.py
```python
import torch
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import yaml
import numpy as np
import matplotlib.pyplot as plt
import random

# 加载配置文件
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# 定义数据预处理
data_transforms = {
    'test': transforms.Compose([
        transforms.Resize((config['test']['img_size'], config['test']['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
}

# 加载数据集
image_datasets = {x: datasets.ImageFolder(root=config[x]['dataset_dir'], transform=data_transforms[x]) for x in ['test']}
dataloaders = {x: DataLoader(image_datasets[x], batch_size=config[x]['batch_size'], shuffle=False, num_workers=4)}
dataset_sizes = {x: len(image_datasets[x]) for x in ['test']}
class_names = image_datasets['test'].classes

# 选择设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 加载预训练的ResNet模型并加载权重
model = models.resnet18(pretrained=False)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, config['train']['num_classes'])
model.load_state_dict(torch.load('best_wheat_model.pth'))
model = model.to(device)
model.eval()   # 设置模型为评估模式

def visualize_predictions(dataloader, num_samples=5):
    all_preds = []
    all_labels = []
    all_images = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_images.extend(inputs.cpu().numpy())

    indices = random.sample(range(len(all_images)), num_samples)
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 5))

    for i, idx in enumerate(indices):
        ax = axes[i]
        image = all_images[idx].transpose(1, 2, 0)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = std * image + mean
        image = np.clip(image, 0, 1)

        label = class_names[all_labels[idx]]
        pred = class_names[all_preds[idx]]

        ax.imshow(image)
        ax.set_title(f'True: {label}\nPred: {pred}')
        ax.axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    visualize_predictions(dataloaders['test'])
```

### 运行步骤总结

1. **克隆项目仓库（如果有的话）**:
    ```bash
    git clone https://github.com/yourusername/wheat_maturity_classification.git
    cd wheat_maturity_classification
    ```

2. **安装依赖项**:
    ```bash
    conda create --name wheat_det_env python=3.8
    conda activate wheat_det_env
    pip install -r requirements.txt
    ```

3. **准备数据集**:
    - 确保你的数据集已经按照上述结构组织好。
    - 确认 `config.yaml` 文件中的路径和参数正确无误。

4. **训练模型**:
    ```bash
    python train.py
    ```

5. **评估模型**:
    ```bash
    python evaluate.py
    ```

6. **运行推理**:
    ```bash
    python infer.py
    ```

7. **可视化数据集**:
    ```bash
    python visualize.py
    ```

### 操作界面

- **选择图片进行检测**: 修改 `infer.py` 中的 `image_path` 变量指向你要检测的图片路径，然后运行 `python infer.py`。
- **批量检测**: 在 `visualize.py` 中设置 `num_samples` 参数为你想要可视化的样本数量，然后运行 `python visualize.py`。

### 详细解释

#### requirements.txt
列出项目所需的所有Python包及其版本。

#### config.yaml
配置数据集路径和其他训练参数，用于图像分类任务。

#### train.py
加载预训练的ResNet模型并使用自定义数据集进行训练。训练完成后打印训练结果，并保存最佳模型。

#### evaluate.py
加载训练好的ResNet模型并对测试集进行评估，打印测试准确率。

#### infer.py
对单张图像进行预测并可视化预测结果。

#### visualize.py
对测试集中的一些样本进行预测并可视化预测结果。


