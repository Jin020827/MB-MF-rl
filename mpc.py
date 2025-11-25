import numpy as np
import torch
from state_model import NeuralNetworkDynamics
import gymnasium as gym
import matplotlib.pyplot as plt

# 主要实现代码
class MPC:

    def __init__(self, state_dim, action_dim, action_low, action_high, model_path):
        self.model = NeuralNetworkDynamics(state_dim, action_dim)
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()  # 设为评估模式

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_low = action_low
        self.action_high = action_high

        # MPC参数
        self.horizon = 10  # 预测时间步长
        self.num_samples = 500  # 动作序列采样数量

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    # 选择动作   
    def select_action(self, state, reward_fn=None):
        if reward_fn is None:
            reward_fn = self._default_reward
            
        # 1. 生成随机动作序列
        action_sequences = self._sample_actions()
        
        # 2. 预测轨迹
        trajectories = self._predict_trajectories(state, action_sequences)
        
        # 3. 评估奖励
        rewards = self._evaluate_trajectories(trajectories, action_sequences, reward_fn)
        
        # 4. 选择最优动作
        best_idx = np.argmax(rewards)
        best_action = action_sequences[best_idx][0]  # 取第一个动作
        
        return best_action
    
    # 采样动作序列
    def _sample_actions(self):
        """生成随机动作序列"""
        return np.random.uniform(
            self.action_low,
            self.action_high,
            (self.num_samples, self.horizon, self.action_dim)
        ).astype(np.float32)
    
    # 批量预测轨迹
    def _predict_trajectories(self, start_state, action_sequences):
        """使用动力学模型预测状态轨迹"""
       
        # 维度验证
        if len(start_state) != self.state_dim:
            raise ValueError(f"State dimension mismatch: expected {self.state_dim}, got {len(start_state)}")
        
        if action_sequences.shape[-1] != self.action_dim:
            raise ValueError(f"Action dimension mismatch: expected {self.action_dim}, got {action_sequences.shape[-1]}")
        
        # 保证输入为numpy数组
        action_sequences = np.asarray(action_sequences, dtype=np.float32)
        start_state_arr = np.asarray(start_state, dtype=np.float32)

        batch_size = action_sequences.shape[0]
        state_dim = start_state_arr.shape[0]

        # 预先将所有数据移到设备
        action_sequences_tensor = torch.from_numpy(action_sequences).float().to(self.device)
        current_states = torch.from_numpy(
            np.tile(start_state_arr, (batch_size, 1)).astype(np.float32)
        ).float().to(self.device)

        # 在GPU上直接构建轨迹张量，避免CPU-GPU切换
        traj_tensor = torch.zeros(batch_size, self.horizon + 1, state_dim, device=self.device, dtype=torch.float32)
        traj_tensor[:, 0, :] = current_states

        # 使用单个torch.no_grad()包装整个时间循环
        with torch.no_grad():
            for t in range(self.horizon):
                actions_t = action_sequences_tensor[:, t, :]
                delta = self.model.predict_next_state(current_states, actions_t)
                next_states = current_states + delta
                traj_tensor[:, t + 1, :] = next_states
                current_states = next_states

        # 最后一次性将结果移回CPU
        traj_array = traj_tensor.cpu().numpy()

        # 转换为列表格式
        trajectories = []
        for i in range(batch_size):
            states = [traj_array[i, j, :].copy() for j in range(self.horizon + 1)]
            trajectories.append(states)

        return trajectories
    
    # 评估轨迹奖励
    def _evaluate_trajectories(self, trajectories, action_sequences, reward_fn):
        """评估轨迹的累积奖励"""
        rewards = np.zeros(len(trajectories))
        
        for i, (states, actions) in enumerate(zip(trajectories, action_sequences)):
            total_reward = 0
            for t in range(self.horizon):
                reward = reward_fn(states[t], actions[t])
                total_reward += reward
            rewards[i] = total_reward
        
        return rewards
    
    # 默认奖励函数
    def _default_reward(self, state, action):
        """默认奖励函数 - 可根据任务修改"""
        # 简单示例：鼓励状态值较大，惩罚大动作
        state_reward = np.sum(state) * 0.01
        action_penalty = -0.001 * np.sum(np.square(action))
        return state_reward + action_penalty
    
    # 动态更新MPC参数
    def update_parameters(self, horizon=None, num_samples=None):
        """动态更新MPC参数"""
        if horizon is not None:
            self.horizon = horizon
        if num_samples is not None:
            self.num_samples = num_samples


# 测试代码
#-------------------------------------------------------------------
# def test_mpc_trajectory(env, mpc, horizon=10, render=True):
#     """
#     测试MPC单条轨迹预测并与真实环境执行对比
    
#     Args:
#         env: Gym环境
#         mpc: MPC控制器实例
#         horizon: 预测步长
#         render: 是否可视化
#     """
#     print(f"\n=== MPC单条轨迹预测测试 ===")
#     print(f"测试1条轨迹，{horizon}步")
    
#     # 存储结果
#     results = {
#         'predicted_states': [],
#         'real_states': [],
#         'actions': [],
#         'state_errors': [],
#         'cumulative_rewards': 0
#     }
    
#     # 重置环境
#     state = env.reset()
#     if isinstance(state, tuple):
#         state = state[0]
#     state = state.astype(np.float32)
    
#     # 存储轨迹数据
#     pred_states_traj = [state.copy()]
#     real_states_traj = [state.copy()]
#     actions_traj = []
#     state_errors_traj = []
#     cumulative_reward = 0
    
#     if render:
#         env.render()
    
#     for step in range(horizon):
#         # 使用MPC选择动作
#         action = mpc.select_action(state)
#         actions_traj.append(action.copy())
        
#         # 在真实环境中执行动作
#         next_state, reward, done, truncated, _ = env.step(action)
#         cumulative_reward += reward
#         real_states_traj.append(next_state.copy())
        
#         # 使用MPC模型预测下一个状态
#         # 创建正确的动作序列维度: (1, horizon, action_dim)
#         # 用当前动作填充整个序列
#         action_sequence = np.tile(action, (1, mpc.horizon, 1)).astype(np.float32)
#         predicted_traj = mpc._predict_trajectories(state, action_sequence)
#         pred_next_state = predicted_traj[0][1]  # 取预测的下一个状态
        
#         pred_states_traj.append(pred_next_state.copy())
        
#         # 计算状态误差
#         state_error = np.linalg.norm(pred_next_state - next_state)
#         state_errors_traj.append(state_error)
        
#         print(f"步 {step+1}: 状态误差 = {state_error:.4f}, 奖励 = {reward:.4f}")
        
#         # 更新状态
#         state = next_state
        
#         if render:
#             env.render()
        
#         if done or truncated:
#             print(f"轨迹在步 {step+1} 提前结束")
#             break
    
#     # 存储结果
#     results['predicted_states'] = pred_states_traj
#     results['real_states'] = real_states_traj
#     results['actions'] = actions_traj
#     results['state_errors'] = state_errors_traj
#     results['cumulative_rewards'] = cumulative_reward
    
#     trajectory_error = np.mean(state_errors_traj)
#     print(f"轨迹平均误差: {trajectory_error:.4f}")
#     print(f"累计奖励: {cumulative_reward:.4f}")
    
#     # 可视化结果
#     if render:
#         env.close()
#     _visualize_single_trajectory(results, horizon)
    
#     return results

# def _visualize_single_trajectory(results, horizon):
#     """可视化单条轨迹的测试结果"""
#     fig, axes = plt.subplots(2, 2, figsize=(15, 10))
#     fig.suptitle('MPC单条轨迹预测 vs 真实环境执行对比', fontsize=16)
    
#     # 1. 状态误差随时间变化
#     ax1 = axes[0, 0]
#     errors = results['state_errors']
#     ax1.plot(range(1, len(errors)+1), errors, marker='o', color='red', linewidth=2)
#     ax1.set_xlabel('时间步')
#     ax1.set_ylabel('状态误差 (L2范数)')
#     ax1.set_title('单步状态预测误差')
#     ax1.grid(True)
    
#     # 在图上标注统计信息
#     avg_error = np.mean(errors)
#     max_error = np.max(errors)
#     ax1.axhline(y=avg_error, color='blue', linestyle='--', label=f'平均误差: {avg_error:.4f}')
#     ax1.legend()
    
#     # 2. 状态对比（选择前3个维度）
#     ax2 = axes[0, 1]
#     pred_states = np.array(results['predicted_states'])
#     real_states = np.array(results['real_states'])
    
#     # 显示前3个状态维度
#     dims_to_show = min(3, pred_states.shape[1])
#     colors = ['red', 'blue', 'green']
#     for dim in range(dims_to_show):
#         ax2.plot(range(len(pred_states)), pred_states[:, dim], 
#                 '--', color=colors[dim], label=f'预测状态 dim{dim}', alpha=0.7)
#         ax2.plot(range(len(real_states)), real_states[:, dim], 
#                 '-', color=colors[dim], label=f'真实状态 dim{dim}', alpha=0.7)
#     ax2.set_xlabel('时间步')
#     ax2.set_ylabel('状态值')
#     ax2.set_title('状态预测 vs 真实值对比 (前3个维度)')
#     ax2.legend()
#     ax2.grid(True)
    
#     # 3. 动作序列可视化
#     ax3 = axes[1, 0]
#     actions = np.array(results['actions'])
#     for act_dim in range(min(3, actions.shape[1])):
#         ax3.plot(range(len(actions)), actions[:, act_dim], 
#                 label=f'动作 dim{act_dim}', marker='o')
#     ax3.set_xlabel('时间步')
#     ax3.set_ylabel('动作值')
#     ax3.set_title('动作序列')
#     ax3.legend()
#     ax3.grid(True)
    
#     # 4. 累计奖励和误差统计
#     ax4 = axes[1, 1]
#     ax4.axis('off')  # 关闭坐标轴
    
#     # 显示统计信息
#     stats_text = f"""统计信息:
#                 轨迹长度: {len(results['actions'])} 步
#                 累计奖励: {results['cumulative_rewards']:.4f}
#                 平均状态误差: {np.mean(results['state_errors']):.4f}
#                 最大状态误差: {np.max(results['state_errors']):.4f}
#                 最小状态误差: {np.min(results['state_errors']):.4f}
#                 状态误差标准差: {np.std(results['state_errors']):.4f}"""
    
#     ax4.text(0.1, 0.9, stats_text, transform=ax4.transAxes, fontsize=12,
#             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
#     plt.tight_layout()
#     plt.show()
    
#     # 打印详细统计信息
#     print(f"\n=== 详细统计信息 ===")
#     print(f"轨迹长度: {len(results['actions'])} 步")
#     print(f"累计奖励: {results['cumulative_rewards']:.4f}")
#     print(f"平均状态误差: {np.mean(results['state_errors']):.4f}")
#     print(f"最大状态误差: {np.max(results['state_errors']):.4f}")
#     print(f"最小状态误差: {np.min(results['state_errors']):.4f}")
#     print(f"状态误差标准差: {np.std(results['state_errors']):.4f}")

# if __name__ == "__main__":
    # # 创建环境和MPC控制器
    # env = gym.make('HalfCheetah-v5', render_mode='human')
    
    # # 获取维度
    # state_dim = env.observation_space.shape[0]  
    # action_dim = env.action_space.shape[0]    

    # print(f"State dim: {state_dim}, Action dim: {action_dim}")

    # # 初始化MPC
    # mpc = MPC(
    #     state_dim=state_dim,
    #     action_dim=action_dim,
    #     action_low=env.action_space.low,
    #     action_high=env.action_space.high,
    #     model_path='dynamics_model.pth'
    # )
    
    # # 测试基本功能
    # print("=== 基本功能测试 ===")
    # test_state = env.observation_space.sample().astype(np.float32)
    # print(f"Test state shape: {test_state.shape}")
    
    # test_actions = np.random.uniform(
    #     env.action_space.low, 
    #     env.action_space.high, 
    #     (10, mpc.horizon, action_dim)  
    # ).astype(np.float32)
    
    # predicted_trajectories = mpc._predict_trajectories(test_state, test_actions)
    # print("Predicted Trajectories Shape:", np.array(predicted_trajectories).shape)
    
    # # 运行单条轨迹对比测试
    # results = test_mpc_trajectory(
    #     env=env, 
    #     mpc=mpc, 
    #     horizon=10, 
    #     render=False  # 设置为True可以可视化环境
    # )
    
    # env.close()