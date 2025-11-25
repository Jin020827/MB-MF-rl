import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
from torch.distributions import Normal
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 设置matplotlib避免中文问题
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# PPO策略网络
class PPOActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(PPOActorCritic, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 共享特征提取层
        self.shared_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        
        # 策略网络
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # 价值网络
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 可训练的对数标准差参数
        self.log_std = nn.Parameter(torch.zeros(action_dim))
    
    def forward(self, state):
        features = self.shared_net(state)
        action_mean = self.actor(features)
        value = self.critic(features)
        return action_mean, value
    
    def get_action(self, state, deterministic=False):
        with torch.no_grad():
            action_mean, value = self.forward(state)
            std = torch.exp(self.log_std)
            
            if deterministic:
                action = action_mean
            else:
                dist = Normal(action_mean, std)
                action = dist.sample()
            
            # 使用tanh确保动作在[-1, 1]范围内
            action = torch.tanh(action)
            log_prob = dist.log_prob(action).sum(dim=-1)
            
            return action.cpu().numpy(), value.cpu().numpy(), log_prob.cpu().numpy()
    
    def evaluate_actions(self, states, actions):
        action_mean, values = self.forward(states)
        std = torch.exp(self.log_std).expand_as(action_mean)
        
        dist = Normal(action_mean, std)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1).mean()
        
        return log_probs, values.squeeze(-1), entropy  # 修复：正确的squeeze

# PPO算法实现
class PPO:
    def __init__(self, state_dim, action_dim, 
                 hidden_dim=256, lr=3e-4, gamma=0.99, gae_lambda=0.95,
                 clip_epsilon=0.2, ppo_epochs=10, batch_size=64):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        
        # 策略网络
        self.policy = PPOActorCritic(state_dim, action_dim, hidden_dim)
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
        self.episode_lengths = []
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy.to(self.device)
        print(f"Using device: {self.device}")
    
    def select_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        action, value, log_prob = self.policy.get_action(state_tensor)
        return action[0], value[0], log_prob[0]
    
    def store_transition(self, state, action, reward, value, done, log_prob):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.log_probs.append(log_prob)
    
    def compute_advantages(self):
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        rewards = np.array(self.rewards)
        values = np.array(self.values)
        dones = np.array(self.dones)
        
        # 确保 values 是一维数组
        if values.ndim > 1:
            values = values.squeeze()
        
        advantages = np.zeros_like(rewards)
        last_advantage = 0
        
        # 反向计算GAE
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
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
        if len(self.states) < self.batch_size:
            return 0
        
        advantages, returns, states = self.compute_advantages()
        actions = torch.FloatTensor(np.array(self.actions)).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(self.log_probs)).to(self.device)
        
        # 多轮PPO更新
        total_loss = 0
        update_count = 0
        
        for _ in range(self.ppo_epochs):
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
                ratio = torch.exp(log_probs - batch_old_log_probs)
                
                # PPO裁剪目标
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                
                # 策略损失
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # 价值损失 - 确保维度匹配
                value_loss = 0.5 * (values - batch_returns).pow(2).mean()
                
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
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.log_probs = []
    
    def save_model(self, path):
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
    
    def load_model(self, path):
        checkpoint = torch.load(path)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

# PPO训练器
class PPOTrainer:
    def __init__(self, env, state_dim, action_dim, 
                 total_timesteps=100000, eval_freq=10000):
        
        self.env = env
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.total_timesteps = total_timesteps
        self.eval_freq = eval_freq
        
        # 初始化PPO
        self.ppo = PPO(state_dim, action_dim)
        
        # 训练统计
        self.episode_rewards = []
        self.episode_lengths = []
        self.evaluation_results = []
        
    def train(self):
        print("Starting PPO training...")
        
        state = self.env.reset()
        if isinstance(state, tuple):
            state = state[0]
        
        episode_reward = 0
        episode_length = 0
        timestep = 0
        
        while timestep < self.total_timesteps:
            # 选择动作
            action, value, log_prob = self.ppo.select_action(state)
            
            # 执行动作
            next_state, reward, done, truncated, _ = self.env.step(action)
            episode_reward += reward
            episode_length += 1
            timestep += 1
            
            # 存储经验
            self.ppo.store_transition(state, action, reward, value, done, log_prob)
            
            # 更新状态
            state = next_state
            
            # 定期更新PPO策略
            if timestep % 2048 == 0 and len(self.ppo.states) >= self.ppo.batch_size:
                loss = self.ppo.update()
                if loss > 0:
                    print(f"Timestep {timestep}: PPO update completed, Loss: {loss:.4f}")
            
            # 定期评估
            if timestep % self.eval_freq == 0:
                eval_reward = self.evaluate(num_episodes=3, render=False)
                self.evaluation_results.append((timestep, eval_reward))
                print(f"Evaluation at timestep {timestep}: Average reward = {eval_reward:.2f}")
            
            # 环境终止处理
            if done or truncated:
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_length)
                
                if len(self.episode_rewards) % 10 == 0:
                    avg_reward = np.mean(self.episode_rewards[-10:])
                    print(f"Episode {len(self.episode_rewards)}: "
                          f"Reward={episode_reward:.2f}, "
                          f"Avg-10={avg_reward:.2f}, "
                          f"Timestep={timestep}")
                
                # 重置环境
                state = self.env.reset()
                if isinstance(state, tuple):
                    state = state[0]
                episode_reward = 0
                episode_length = 0
        
        print("Training completed!")
        return self.episode_rewards
    
    def evaluate(self, num_episodes=10, render=False):
        episode_rewards = []
        
        for episode in range(num_episodes):
            state = self.env.reset()
            if isinstance(state, tuple):
                state = state[0]
            
            episode_reward = 0
            done = False
            truncated = False
            
            while not (done or truncated):
                action, _, _ = self.ppo.select_action(state)
                next_state, reward, done, truncated, _ = self.env.step(action)
                episode_reward += reward
                state = next_state
                
                if render:
                    self.env.render()
            
            episode_rewards.append(episode_reward)
        
        avg_reward = np.mean(episode_rewards)
        return avg_reward
    
    def plot_training_progress(self):
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Episode rewards
        axes[0, 0].plot(self.episode_rewards)
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True)
        
        # Moving average rewards
        window_size = max(1, len(self.episode_rewards) // 20)
        if window_size > 1 and len(self.episode_rewards) >= window_size:
            moving_avg = np.convolve(self.episode_rewards, 
                                   np.ones(window_size)/window_size, mode='valid')
            axes[0, 1].plot(moving_avg)
            axes[0, 1].set_title(f'Moving Average Rewards (window={window_size})')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Reward')
            axes[0, 1].grid(True)
        
        # Episode lengths
        axes[1, 0].plot(self.episode_lengths)
        axes[1, 0].set_title('Episode Lengths')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Steps')
        axes[1, 0].grid(True)
        
        # Training losses
        if self.ppo.train_losses:
            axes[1, 1].plot(self.ppo.train_losses)
            axes[1, 1].set_title('PPO Training Loss')
            axes[1, 1].set_xlabel('Update Step')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.show()

# 测试PPO算法
def test_ppo_baseline():
    """Test pure PPO algorithm on HalfCheetah environment"""
    # 创建环境
    env = gym.make('HalfCheetah-v5')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    print(f"Environment: {env.unwrapped.spec.id}")
    print(f"State dimension: {state_dim}, Action dimension: {action_dim}")
    
    # 初始化PPO训练器
    trainer = PPOTrainer(
        env=env,
        state_dim=state_dim,
        action_dim=action_dim,
        total_timesteps=50000,  # 与MB-MF相同的训练步数
        eval_freq=10000
    )
    
    # 训练
    rewards = trainer.train()
    
    # 最终评估
    final_reward = trainer.evaluate(num_episodes=10, render=False)
    print(f"Final evaluation (10 episodes): Average reward = {final_reward:.2f}")
    
    # 绘制训练进度
    trainer.plot_training_progress()
    
    # 保存模型
    trainer.ppo.save_model('ppo_baseline_model.pth')
    print("Model saved as 'ppo_baseline_model.pth'")
    
    env.close()
    
    return trainer, final_reward

if __name__ == "__main__":
    ppo_trainer, final_reward = test_ppo_baseline()