import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Normal
import gymnasium as gym
import matplotlib.pyplot as plt
from mpc import MPC

# PPO策略网络
class PPOPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, log_std_init=-0.5):
        super(PPOPolicy, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 策略网络
        self.policy_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # 价值网络
        self.value_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 可训练的对数标准差参数
        self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)
    
    def forward(self, state):
        """前向传播"""
        return self.policy_net(state), self.value_net(state)
    
    def get_action(self, state, deterministic=False):
        """采样动作"""
        with torch.no_grad():
            mean, value = self.forward(state)
            std = torch.exp(self.log_std)
            
            if deterministic:
                action = mean
            else:
                dist = Normal(mean, std)
                action = dist.sample()
            
            # 确保动作在合理范围内
            action = torch.tanh(action)
            return action.cpu().numpy(), value.cpu().numpy().item()
    
    def evaluate_actions(self, states, actions):
        """评估动作的概率和熵"""
        mean, values = self.forward(states)
        std = torch.exp(self.log_std).expand_as(mean)
        
        dist = Normal(mean, std)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy().mean()
        
        return log_probs, values, entropy

# PPO算法实现
class PPO:
    def __init__(self, state_dim, action_dim, mpc_controller=None, 
                 hidden_dim=256, lr=3e-4, gamma=0.99, gae_lambda=0.95,
                 clip_epsilon=0.2, ppo_epochs=10, batch_size=64):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.mpc = mpc_controller
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        
        # 策略网络
        self.policy = PPOPolicy(state_dim, action_dim, hidden_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        # 经验缓冲区
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.log_probs = []
        
        # 训练统计
        self.train_losses = []
        self.episode_rewards = []
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy.to(self.device)
    
    def select_action(self, state, use_mpc=True):
        """选择动作，可以选择使用MPC或PPO策略"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        if use_mpc and self.mpc is not None:
            # 使用MPC选择动作
            mpc_action = self.mpc.select_action(state)
            # 将MPC动作转换为合适的格式
            mpc_action = np.clip(mpc_action, -1, 1)  # 假设动作空间在[-1,1]
                
            # 使用PPO评估MPC动作的价值
            with torch.no_grad():
                _, value = self.policy(state_tensor)
                
            action = mpc_action
            value = value.squeeze().cpu().numpy()
            
        else:
            # 使用PPO策略
            action, value = self.policy.get_action(state_tensor)
            action = action[0]  # 移除批次维度
            value = value[0] if isinstance(value, np.ndarray) else value
        
        # 创建log_prob（简化处理）
        log_prob = torch.zeros(1, self.action_dim)
        
        return action, value, log_prob
    
    def store_transition(self, state, action, reward, value, done, log_prob):
        """存储经验"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.log_probs.append(log_prob)
    
    def compute_advantages(self):
        """计算GAE优势函数"""
        # 确保所有值都在CPU上
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        rewards = np.array(self.rewards)
        
        # 将values转换为numpy数组（确保在CPU上）
        values = []
        for v in self.values:
            if isinstance(v, torch.Tensor):
                values.append(v.cpu().numpy()).item()
            else:
                values.append(v)
        values = np.array(values)
        
        dones = np.array(self.dones)
        
        advantages = np.zeros_like(rewards)
        last_advantage = 0
        
        # 反向计算GAE
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0  # 终止状态的值为0
            else:
                next_value = values[t + 1] * (1 - dones[t])
            
            delta = rewards[t] + self.gamma * next_value - values[t]
            advantages[t] = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_advantage
            last_advantage = advantages[t]
        
        returns = advantages + values
        
        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return (torch.FloatTensor(advantages).to(self.device),
                torch.FloatTensor(returns).to(self.device),
                states)
    
    def update(self):
        """更新策略网络"""
        if len(self.states) < self.batch_size:
            return 0
        
        advantages, returns, states = self.compute_advantages()
        actions = torch.FloatTensor(np.array(self.actions)).to(self.device)
        old_log_probs = torch.cat(self.log_probs).to(self.device)
        
        # 多轮PPO更新
        total_loss = 0
        update_count = 0
        
        for _ in range(self.ppo_epochs):
            # 随机打乱数据
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            for start in range(0, len(indices), self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]
                
                if len(batch_indices) == 0:
                    continue
                    
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                
                # 评估当前策略
                log_probs, values, entropy = self.policy.evaluate_actions(
                    batch_states, batch_actions
                )
                
                # 计算概率比
                ratio = torch.exp(log_probs.sum(dim=-1) - batch_old_log_probs.sum(dim=-1))
                
                # PPO裁剪目标
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                
                # 策略损失
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # 价值损失
                value_loss = 0.5 * (values.squeeze() - batch_returns).pow(2).mean()
                
                # 熵正则化
                entropy_loss = -0.01 * entropy
                
                # 总损失
                loss = policy_loss + value_loss + entropy_loss
                
                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
                
                total_loss += loss.item()
                update_count += 1
        
        # 清空缓冲区
        self.clear_buffer()
        
        avg_loss = total_loss / update_count if update_count > 0 else 0
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def clear_buffer(self):
        """清空经验缓冲区"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.log_probs = []
    
    def save_model(self, path):
        """保存模型"""
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
    
    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

# 使用MPC初始化的PPO训练器
class MPCInitializedPPO:
    def __init__(self, env, mpc_controller, state_dim, action_dim, 
                 total_timesteps=100000, mpc_phase_steps=5000,
                 use_mpc_guidance=True, mpc_decay=0.995):
        
        self.env = env
        self.mpc = mpc_controller
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.total_timesteps = total_timesteps
        self.mpc_phase_steps = mpc_phase_steps
        self.use_mpc_guidance = use_mpc_guidance
        self.mpc_decay = mpc_decay
        
        # 初始化PPO
        self.ppo = PPO(state_dim, action_dim, mpc_controller)
        
        # 训练统计
        self.episode_rewards = []
        self.episode_lengths = []
        
    def train(self):
        """训练PPO算法，使用MPC进行初始化指导"""
        print("开始MPC初始化的PPO训练...")
        
        state = self.env.reset()
        if isinstance(state, tuple):
            state = state[0]
        
        episode_reward = 0
        episode_length = 0
        timestep = 0
        
        # MPC指导概率（随时间衰减）
        current_mpc_prob = 1.0 if self.use_mpc_guidance else 0.0
        
        while timestep < self.total_timesteps:
            # 判断是否使用MPC指导
            use_mpc_phase = timestep < self.mpc_phase_steps
            use_mpc = np.random.random() < current_mpc_prob if use_mpc_phase else False
            
            # 选择动作
            action, value, log_prob = self.ppo.select_action(state, use_mpc=use_mpc)
            
            # 执行动作
            next_state, reward, done, truncated, _ = self.env.step(action)
            episode_reward += reward
            episode_length += 1
            timestep += 1
            
            # 存储经验
            self.ppo.store_transition(state, action, reward, value, done, log_prob)
            
            # 更新状态
            state = next_state
            
            # 更新PPO策略
            if timestep % 2048 == 0 and len(self.ppo.states) >= self.ppo.batch_size:
                loss = self.ppo.update()
                if loss > 0:
                    print(f"Timestep {timestep}: PPO更新完成，损失: {loss:.4f}")
            
            # 环境终止处理
            if done or truncated:
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_length)
                
                print(f"Episode {len(self.episode_rewards)}: "
                      f"奖励={episode_reward:.2f}, 长度={episode_length}, "
                      f"MPC概率={current_mpc_prob:.3f}")
                
                # 重置环境
                state = self.env.reset()
                if isinstance(state, tuple):
                    state = state[0]
                episode_reward = 0
                episode_length = 0
                
                # 衰减MPC指导概率
                if self.use_mpc_guidance:
                    current_mpc_prob *= self.mpc_decay
                    current_mpc_prob = max(current_mpc_prob, 0.0)
        
        print("训练完成!")
        return self.episode_rewards
    
    def evaluate(self, num_episodes=10, render=False):
        """评估训练好的策略"""
        print(f"评估策略，进行 {num_episodes} 回合...")
        
        episode_rewards = []
        
        for episode in range(num_episodes):
            state = self.env.reset()
            if isinstance(state, tuple):
                state = state[0]
            
            episode_reward = 0
            done = False
            truncated = False
            
            while not (done or truncated):
                # 使用PPO策略（不使用MPC）
                action, _, _ = self.ppo.select_action(state, use_mpc=False)
                
                next_state, reward, done, truncated, _ = self.env.step(action)
                episode_reward += reward
                state = next_state
                
                if render:
                    self.env.render()
            
            episode_rewards.append(episode_reward)
            print(f"评估回合 {episode + 1}: 奖励 = {episode_reward:.2f}")
        
        avg_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)
        
        print(f"评估结果: 平均奖励 = {avg_reward:.2f} ± {std_reward:.2f}")
        return episode_rewards
    
    def plot_training_progress(self, eval_rewards=None):
        """Plot training progress with evaluation results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Episode rewards (训练过程中的奖励)
        if self.episode_rewards:
            axes[0, 0].plot(self.episode_rewards)
            axes[0, 0].set_title('Training Episode Rewards')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Reward')
            axes[0, 0].grid(True)
        else:
            axes[0, 0].text(0.5, 0.5, 'No training reward data', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=axes[0, 0].transAxes)
            axes[0, 0].set_title('Training Episode Rewards')
        
        # 2. Evaluation rewards (最终评估结果)
        if eval_rewards:
            axes[0, 1].plot(eval_rewards, 'o-', markersize=6)
            axes[0, 1].set_title('Evaluation Rewards')
            axes[0, 1].set_xlabel('Evaluation Episode')
            axes[0, 1].set_ylabel('Reward')
            axes[0, 1].grid(True)
            
            # 显示评估统计信息
            avg_eval = np.mean(eval_rewards)
            axes[0, 1].axhline(y=avg_eval, color='r', linestyle='--', 
                            label=f'Average: {avg_eval:.2f}')
            axes[0, 1].legend()
        else:
            axes[0, 1].text(0.5, 0.5, 'No evaluation data', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Evaluation Rewards')
        
        # 3. Episode lengths
        if self.episode_lengths:
            axes[1, 0].plot(self.episode_lengths)
            axes[1, 0].set_title('Episode Lengths')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Steps')
            axes[1, 0].grid(True)
        else:
            axes[1, 0].text(0.5, 0.5, 'No length data', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Episode Lengths')
        
        # 4. Training losses
        if hasattr(self.ppo, 'train_losses') and self.ppo.train_losses:
            axes[1, 1].plot(self.ppo.train_losses)
            axes[1, 1].set_title('PPO Training Loss')
            axes[1, 1].set_xlabel('Update Step')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].grid(True)
        else:
            axes[1, 1].text(0.5, 0.5, 'No loss data', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('PPO Training Loss')
        
        plt.tight_layout()
        plt.show()

# 测试代码
def test_mpc_ppo_integration():
    """测试MPC和PPO的集成"""
    # 创建环境
    env = gym.make('HalfCheetah-v5', render_mode=None)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    print(f"环境: {env.unwrapped.spec.id}")
    print(f"状态维度: {state_dim}, 动作维度: {action_dim}")
    
    # 初始化MPC控制器
    mpc = MPC(
        state_dim=state_dim,
        action_dim=action_dim,
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        model_path='dynamics_model.pth'
    )
    
    # # 初始化MPC-PPO训练器
    trainer = MPCInitializedPPO(
        env=env,
        mpc_controller=mpc,
        state_dim=state_dim,
        action_dim=action_dim,
        total_timesteps=50000,
        mpc_phase_steps=10000,
        use_mpc_guidance=True,
        mpc_decay=0.99
    )
    
    # 训练
    rewards = trainer.train()
    
    # 评估
    eval_rewards = trainer.evaluate(num_episodes=5, render=False)
    
    # 绘制训练进度
    trainer.plot_training_progress(eval_rewards=eval_rewards)
    
    # 保存模型
    trainer.ppo.save_model('ppo_mpc_model.pth')
    print("模型已保存为 'ppo_mpc_model.pth'")
    
    env.close()

if __name__ == "__main__":
    test_mpc_ppo_integration()