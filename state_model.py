import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
from collections import deque
import random
import matplotlib.pyplot as plt

# 检测可用设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 神经网络动力学模型
class NeuralNetworkDynamics(nn.Module):
    # 初始化网络结构
    def __init__(self, state_dim, action_dim, hidden_dim=512):
        super(NeuralNetworkDynamics, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 论文中使用的网络结构
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim)  # 输出状态变化量 Δs
        )

    # 前向传播 
    def forward(self, state, action):
        # 输入状态和动作，输出状态变化量
        x = torch.cat([state, action], dim=-1)
        delta_state = self.net(x)
        return delta_state
    
    # 预测下一个状态
    def predict_next_state(self, state, action):
        # 预测下一个状态: s_{t+1} = s_t + Δs
        with torch.no_grad():
            delta_state = self.forward(state, action)
            next_state = state + delta_state
            return next_state

# 动力学模型训练器
class DynamicsTrainer:
    # 初始化训练器
    def __init__(self, state_dim, action_dim, hidden_dim=512, lr=1e-3):
        """
        初始化动力学模型训练器
        :param state_dim: 环境状态的维度
        :param action_dim: 环境动作的维度
        :param hidden_dim: 神经网络隐藏层维度，默认512
        :param lr: 优化器学习率，默认1e-3
        """
        # 初始化动力学神经网络模型并移至指定计算设备（GPU/CPU）
        self.model = NeuralNetworkDynamics(state_dim, action_dim, hidden_dim).to(device)
        # 初始化Adam优化器，用于更新模型参数
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        # 初始化均方误差损失函数，适用于回归任务（预测状态变化量）
        self.criterion = nn.MSELoss()
        
        # 数据标准化参数初始化，后续在compute_normalization中计算赋值
        self.state_mean = None  # 状态数据的均值
        self.state_std = None   # 状态数据的标准差
        self.action_mean = None # 动作数据的均值
        self.action_std = None  # 动作数据的标准差
        self.delta_mean = None  # 状态变化量的均值
        self.delta_std = None   # 状态变化量的标准差
        
    # 收集随机数据
    def collect_random_data(self, env, num_steps=10000):
        """
        从环境中随机采集交互数据（无策略探索）
        :param env: OpenAI Gym格式的环境实例
        :param num_steps: 要采集的交互步数，默认10000
        :return: 存储状态、动作、下一状态、状态变化量的字典列表
        """
        print("Collecting random data...")
        buffer = []  # 数据缓冲区，存储采集的交互数据
        state = env.reset()  # 重置环境，获取初始状态
        # 处理部分环境reset返回元组的情况（如Gymnasium返回(state, info)）
        if isinstance(state, tuple):
            state = state[0]
            
        for step in range(num_steps):
            action = env.action_space.sample()  # 从动作空间随机采样动作
            # 执行动作，获取环境反馈
            next_state, reward, done, truncated, _ = env.step(action)
            
            # 将单步交互数据存入缓冲区
            buffer.append({
                'state': state.copy(),
                'action': action.copy(),
                'next_state': next_state.copy(),
                'delta_state': (next_state - state).copy()  # 计算状态变化量
            })
            
            # 环境终止/截断时重置环境，否则更新当前状态
            if done or truncated:
                state = env.reset()
                if isinstance(state, tuple):
                    state = state[0]
            else:
                state = next_state
                
            # 每采集1000步打印进度
            if step % 1000 == 0:
                print(f"Collected {step}/{num_steps} steps")
                
        return buffer
    
    # 计算数据标准化参数
    def compute_normalization(self, buffer):
        """
        计算数据标准化参数，消除量纲影响提升训练稳定性
        :param buffer: 采集的原始交互数据缓冲区
        """
        # 从缓冲区提取所有状态、动作、状态变化量并转换为numpy数组
        states = np.array([d['state'] for d in buffer])
        actions = np.array([d['action'] for d in buffer])
        deltas = np.array([d['delta_state'] for d in buffer])
        
        # 计算各维度的均值和标准差，转换为Tensor并移至计算设备
        self.state_mean = torch.FloatTensor(states.mean(axis=0)).to(device)
        self.state_std = torch.FloatTensor(states.std(axis=0)).to(device)
        self.action_mean = torch.FloatTensor(actions.mean(axis=0)).to(device)
        self.action_std = torch.FloatTensor(actions.std(axis=0)).to(device)
        self.delta_mean = torch.FloatTensor(deltas.mean(axis=0)).to(device)
        self.delta_std = torch.FloatTensor(deltas.std(axis=0)).to(device)
        
        # 避免除零错误：将极小标准差设为1.0
        self.state_std[self.state_std < 1e-12] = 1.0
        self.action_std[self.action_std < 1e-12] = 1.0
        self.delta_std[self.delta_std < 1e-12] = 1.0
        
    # 标准化数据
    def normalize_data(self, state, action, delta_state):
        """
        对状态、动作、状态变化量进行标准化处理：(数据-均值)/标准差
        :param state: 状态Tensor
        :param action: 动作Tensor
        :param delta_state: 状态变化量Tensor
        :return: 标准化后的状态、动作、状态变化量
        """
        state_norm = (state - self.state_mean) / self.state_std
        action_norm = (action - self.action_mean) / self.action_std
        delta_norm = (delta_state - self.delta_mean) / self.delta_std
        return state_norm, action_norm, delta_norm
    
    # 反标准化状态变化量
    def denormalize_delta(self, delta_norm):
        """
        对标准化的状态变化量进行反标准化，恢复原始量纲
        :param delta_norm: 标准化后的状态变化量Tensor
        :return: 原始量纲的状态变化量Tensor
        """
        return delta_norm * self.delta_std + self.delta_mean
    
    # 训练动力学模型
    def train(self, buffer, num_epochs=100, batch_size=256, validation_ratio=0.2):
        """
        训练动力学模型，包含数据标准化、训练/验证集划分、批量训练和验证
        :param buffer: 原始交互数据缓冲区
        :param num_epochs: 训练轮数，默认100
        :param batch_size: 批量大小，默认256
        :param validation_ratio: 验证集占比，默认0.2
        :return: 训练损失列表、验证损失列表
        """
        print("Training dynamics model...")
        
        # 计算数据标准化参数
        self.compute_normalization(buffer)
        
        # 划分训练集和验证集
        split_idx = int(len(buffer) * (1 - validation_ratio))
        train_buffer = buffer[:split_idx]
        val_buffer = buffer[split_idx:]
        
        train_losses = []  # 记录每轮训练损失
        val_losses = []    # 记录验证损失
        
        for epoch in range(num_epochs):
            self.model.train()  # 将模型设为训练模式
            epoch_losses = []   # 记录当前轮次的批次损失
            
            random.shuffle(train_buffer)  # 打乱训练数据，避免顺序依赖
            
            # 批量遍历训练数据
            for i in range(0, len(train_buffer), batch_size):
                batch = train_buffer[i:i+batch_size]
                
                # 将批次数据转换为Tensor并移至计算设备
                states = torch.FloatTensor([d['state'] for d in batch]).to(device)
                actions = torch.FloatTensor([d['action'] for d in batch]).to(device)
                deltas = torch.FloatTensor([d['delta_state'] for d in batch]).to(device)
                
                # 数据标准化
                states_norm, actions_norm, deltas_norm = self.normalize_data(
                    states, actions, deltas
                )
                
                # 添加高斯噪声，提升模型鲁棒性
                states_norm += torch.randn_like(states_norm) * 0.01
                actions_norm += torch.randn_like(actions_norm) * 0.01
                deltas_norm += torch.randn_like(deltas_norm) * 0.01
                
                # 前向传播，预测标准化的状态变化量
                pred_deltas_norm = self.model(states_norm, actions_norm)
                
                # 计算损失
                loss = self.criterion(pred_deltas_norm, deltas_norm)
                
                # 反向传播与优化
                self.optimizer.zero_grad()  # 清空梯度
                loss.backward()             # 计算梯度
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)  # 梯度裁剪防爆炸
                self.optimizer.step()       # 更新模型参数
                
                epoch_losses.append(loss.item())  # 记录批次损失
            
            # 计算当前轮次平均训练损失
            train_loss = np.mean(epoch_losses)
            train_losses.append(train_loss)
            
            # 每100轮执行一次验证
            if epoch % 100 == 0 and val_buffer:
                self.model.eval()  # 将模型设为评估模式
                val_loss = self.validate(val_buffer)  # 计算验证损失
                val_losses.append(val_loss)
                print(f"Epoch {epoch:3d}/{num_epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        # 训练完成保存模型
        print("Training completed.")
        torch.save(self.model.state_dict(), "dynamics_model.pth")

        return train_losses, val_losses
    
    # 在验证集上评估模型
    def validate(self, val_buffer, batch_size=256):
        """
        在验证集上评估模型，计算平均均方误差损失
        :param val_buffer: 验证集数据缓冲区
        :param batch_size: 批量大小，默认256
        :return: 验证集平均损失
        """
        losses = []
        
        # 禁用梯度计算，节省内存和计算资源
        with torch.no_grad():
            for i in range(0, len(val_buffer), batch_size):
                batch = val_buffer[i:i+batch_size]
                
                # 数据转换与标准化
                states = torch.FloatTensor([d['state'] for d in batch]).to(device)
                actions = torch.FloatTensor([d['action'] for d in batch]).to(device)
                deltas = torch.FloatTensor([d['delta_state'] for d in batch]).to(device)
                states_norm, actions_norm, deltas_norm = self.normalize_data(
                    states, actions, deltas
                )
                
                # 前向传播预测
                pred_deltas_norm = self.model(states_norm, actions_norm)
                # 计算损失
                loss = self.criterion(pred_deltas_norm, deltas_norm)
                losses.append(loss.item())
        
        return np.mean(losses)  # 返回验证集平均损失
    
    # 多步预测验证，评估模型的长程预测能力（H-step validation）
    def multi_step_validation(self, val_buffer, horizon=10):
        """
        多步预测验证，评估模型的长程预测能力（H-step validation）
        :param val_buffer: 验证集数据缓冲区
        :param horizon: 多步预测的步数，默认10
        :return: 多步预测的平均误差
        """
        self.model.eval()
        errors = []
        
        with torch.no_grad():
            # 取前100个样本进行验证，减少计算开销
            for data in val_buffer[:100]:  
                true_states = [data['state']]
                true_actions = [data['action']]
                
                # 构建多步动作序列（简化：随机生成动作，实际应使用真实交互动作）
                for _ in range(horizon - 1):
                    action = np.random.uniform(-1, 1, size=true_actions[0].shape)
                    true_actions.append(action)
                
                # 初始化预测状态和当前状态
                pred_states = [true_states[0].copy()]
                current_state = torch.FloatTensor(true_states[0]).to(device)
                
                # 逐步执行多步预测
                for i in range(horizon - 1):
                    action = torch.FloatTensor(true_actions[i]).to(device)
                    # 数据标准化
                    state_norm = (current_state - self.state_mean) / self.state_std
                    action_norm = (action - self.action_mean) / self.action_std
                    
                    # 预测状态变化量并反标准化
                    pred_delta_norm = self.model(
                        state_norm.unsqueeze(0), 
                        action_norm.unsqueeze(0)
                    )
                    pred_delta = self.denormalize_delta(pred_delta_norm.squeeze(0))
                    
                    # 更新当前状态，用于下一步预测
                    next_state = current_state + pred_delta
                    pred_states.append(next_state.cpu().numpy())
                    current_state = next_state
                
                # 计算多步预测的平均误差（状态变化的范数）
                if len(pred_states) > 1:
                    error = np.mean([np.linalg.norm(pred_states[i+1] - pred_states[i]) 
                                   for i in range(len(pred_states)-1)])
                    errors.append(error)
        
        return np.mean(errors) if errors else 0.0
    


# 测试代码
# ------------------------------------
# class SimpleMPC:
#     """
#     简单的模型预测控制器（论文中的随机采样方法）
#     """
#     def __init__(self, dynamics_model, horizon=5, num_samples=1000):
#         self.dynamics_model = dynamics_model
#         self.horizon = horizon
#         self.num_samples = num_samples
    
#     def select_action(self, state, env, reward_fn):
#         """
#         使用随机采样方法选择动作（论文中的方法）
#         """
#         best_reward = -float('inf')
#         best_action = env.action_space.sample()
        
#         state_tensor = torch.FloatTensor(state).to(device)
        
#         for _ in range(self.num_samples):
#             # 生成候选动作序列
#             action_sequence = []
#             for _ in range(self.horizon):
#                 action = env.action_space.sample()
#                 action_sequence.append(action)
            
#             # 预测轨迹并计算累计奖励
#             total_reward = 0
#             current_state = state_tensor.clone()
            
#             for t in range(self.horizon):
#                 action = torch.FloatTensor(action_sequence[t]).to(device)
                
#                 # 使用动力学模型预测下一个状态
#                 with torch.no_grad():
#                     # 标准化
#                     state_norm = (current_state - self.dynamics_model.state_mean) / self.dynamics_model.state_std
#                     action_norm = (action - self.dynamics_model.action_mean) / self.dynamics_model.action_std
                    
#                     pred_delta_norm = self.dynamics_model.model(
#                         state_norm.unsqueeze(0), 
#                         action_norm.unsqueeze(0)
#                     )
#                     pred_delta = self.dynamics_model.denormalize_delta(pred_delta_norm.squeeze(0))
                    
#                     next_state = current_state + pred_delta
                
#                 # 计算奖励
#                 reward = reward_fn(current_state.cpu().numpy(), action.cpu().numpy())
#                 total_reward += reward
                
#                 current_state = next_state
            
#             # 更新最佳动作
#             if total_reward > best_reward:
#                 best_reward = total_reward
#                 best_action = action_sequence[0]  # 只执行第一个动作
        
#         return best_action

# def test_dynamics_model():
#     """
#     测试动力学模型的拟合程度
#     """
#     # 创建环境
#     env = gym.make('HalfCheetah-v5')
#     state_dim = env.observation_space.shape[0]
#     action_dim = env.action_space.shape[0]
    
#     print(f"Testing Dynamics Model on {env.unwrapped.spec.id}")
#     print(f"State dimension: {state_dim}, Action dimension: {action_dim}")
    
#     # 创建训练器
#     trainer = DynamicsTrainer(state_dim, action_dim)
    
#     # 收集数据
#     buffer = trainer.collect_random_data(env, num_steps=5000)
#     print(f"Collected {len(buffer)} data samples")
    
#     # 训练模型
#     train_losses, val_losses = trainer.train(
#         buffer, 
#         num_epochs=2000, 
#         batch_size=256
#     )
    
#     # 保存模型
#     torch.save(trainer.model.state_dict(), 'dynamics_model.pth')
#     print("Saved trained dynamics model to 'dynamics_model.pth'")

#     # 绘制训练曲线
#     plt.figure(figsize=(12, 4))
    
#     plt.subplot(1, 2, 1)
#     plt.plot(train_losses)
#     plt.title('Training Loss')
#     plt.xlabel('Epoch')
#     plt.ylabel('MSE Loss')
#     plt.grid(True)
    
#     plt.subplot(1, 2, 2)
#     plt.plot(range(0, 2000, 100), val_losses)
#     plt.title('Validation Loss')
#     plt.xlabel('Epoch')
#     plt.ylabel('MSE Loss')
#     plt.grid(True)
    
#     plt.tight_layout()
#     plt.show()
    
#     # 多步验证
#     multi_step_error = trainer.multi_step_validation(buffer, horizon=5)
#     print(f"Multi-step (H=5) validation error: {multi_step_error:.6f}")
    
#     # 单步预测测试
#     print("\nSingle-step prediction test:")
#     test_samples = random.sample(buffer, 5)
    
#     trainer.model.eval()
#     with torch.no_grad():
#         for i, sample in enumerate(test_samples):
#             state = torch.FloatTensor(sample['state']).unsqueeze(0).to(device)
#             action = torch.FloatTensor(sample['action']).unsqueeze(0).to(device)
#             true_delta = torch.FloatTensor(sample['delta_state']).unsqueeze(0).to(device)
            
#             # 标准化
#             state_norm, action_norm, delta_norm = trainer.normalize_data(state, action, true_delta)
            
#             # 预测
#             pred_delta_norm = trainer.model(state_norm, action_norm)
#             pred_delta = trainer.denormalize_delta(pred_delta_norm)
            
#             error = torch.norm(pred_delta - true_delta).item()
#             print(f"Sample {i}: Prediction error = {error:.6f}")
    
#     env.close()
    
#     return trainer

# if __name__ == "__main__":
#     # 运行测试
#     trained_trainer = test_dynamics_model()
    